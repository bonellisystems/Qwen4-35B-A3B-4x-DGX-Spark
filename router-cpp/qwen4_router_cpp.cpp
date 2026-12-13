// qwen4_router_cpp.cpp — Zero-GIL C++20 Multi-Reactor epoll Prefix-Aware Router for Qwen4-35B-A3B.
//
// Zero external dependencies (Linux POSIX + C++20 stdlib only).
// Build: g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -pthread -o qwen4_router_cpp qwen4_router_cpp.cpp
//
// Architecture:
//   - Multi-reactor non-blocking epoll I/O engine (1 accept thread + W epoll worker threads).
//   - SO_REUSEADDR, listen(..., 1024), TCP_NODELAY on both client and upstream sockets.
//   - Persistent per-backend HTTP/1.1 keep-alive connection pool (default 256/backend) with
//     automatic 1x transparent retry on stale upstream EOF/reset and strict disconnect isolation.
//   - Zero-copy / immediate-flush SSE streaming (handles upstream chunked, Content-Length, and
//     HTTP/1.0 EOF streaming, emitting HTTP/1.1 Transfer-Encoding: chunked with immediate flush).
//   - Exact RFC 7693 BLAKE2b-64 consistent-hash KV-prefix affinity (matching qwen4_router.py),
//     Dreaming Tier 2 hot-reloadable prefix pins (POST /v1/dream/reload), >=2 inflight spillover,
//     and configurable per-backend concurrency cap (--max-per-backend 64).
//   - Transparent Anthropic /v1/messages passthrough (anthropic-version, anthropic-beta, x-api-key).
//   - Optional --fallback-py-url / --orchestrator-url delegation for multi-pass -loop/-max/-best3.

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <optional>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    return out;
}

std::string_view trim_ascii(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

void append_json_escaped(std::string& out, std::string_view s) {
    for (unsigned char c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
}

std::string json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    append_json_escaped(out, s);
    out.push_back('"');
    return out;
}

bool set_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void set_tcp_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

// ============================================================================
// Exact RFC 7693 BLAKE2b (unkeyed, digest_size=8 -> uint64 big-endian + hex)
// Matches Python's hashlib.blake2b(data, digest_size=8) bit-for-bit.
// ============================================================================
struct Blake2b64Result {
    uint64_t be_value = 0;
    std::string hex;
};

Blake2b64Result blake2b_64(const void* data, size_t len) {
    static constexpr uint64_t kIV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    static constexpr uint8_t kSigma[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    };
    auto rotr64 = [](uint64_t x, unsigned n) -> uint64_t {
        return (x >> n) | (x << (64u - n));
    };
    auto load_le64 = [](const uint8_t* p) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        return v;
    };

    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = kIV[i];
    // Parameter block: fanout=1, depth=1, digest_length=8
    h[0] ^= 0x01010000ULL ^ 8ULL;

    auto compress = [&](const uint8_t block[128], uint64_t t_lo, uint64_t t_hi, bool last) {
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = load_le64(block + i * 8);
        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = kIV[i];
        }
        v[12] ^= t_lo;
        v[13] ^= t_hi;
        if (last) v[14] = ~v[14];

        auto G = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[b] + x;
            v[d] = rotr64(v[d] ^ v[a], 32);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 24);
            v[a] = v[a] + v[b] + y;
            v[d] = rotr64(v[d] ^ v[a], 16);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 63);
        };

        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = kSigma[r];
            G(0, 4, 8, 12, m[s[0]], m[s[1]]);
            G(1, 5, 9, 13, m[s[2]], m[s[3]]);
            G(2, 6, 10, 14, m[s[4]], m[s[5]]);
            G(3, 7, 11, 15, m[s[6]], m[s[7]]);
            G(0, 5, 10, 15, m[s[8]], m[s[9]]);
            G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7, 8, 13, m[s[12]], m[s[13]]);
            G(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    };

    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t offset = 0;
    uint64_t t_lo = 0, t_hi = 0;
    while (len - offset > 128) {
        t_lo += 128;
        if (t_lo < 128) ++t_hi;
        compress(bytes + offset, t_lo, t_hi, false);
        offset += 128;
    }
    uint8_t final_block[128];
    std::memset(final_block, 0, sizeof(final_block));
    const size_t rem = len - offset;
    if (rem > 0) std::memcpy(final_block, bytes + offset, rem);
    t_lo += rem;
    if (t_lo < rem) ++t_hi;
    compress(final_block, t_lo, t_hi, true);

    uint8_t digest[8];
    std::memcpy(digest, &h[0], 8);
    uint64_t be = 0;
    char hexbuf[17];
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        be = (be << 8) | digest[i];
        hexbuf[i * 2] = kHex[(digest[i] >> 4) & 0xF];
        hexbuf[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    hexbuf[16] = '\0';
    return {be, std::string(hexbuf, 16)};
}

// ============================================================================
// Strict RFC 8259 JSON Scanner + Lossless Top-Level Field Extractor
// ============================================================================
struct TopField {
    std::string key;
    size_t raw_start = 0;
    size_t raw_end = 0;
};

struct ParsedRequestJson {
    bool ok = false;
    std::string error;
    std::vector<TopField> fields;
    std::string model;
    bool stream = false;
    bool has_loop_depth = false;
    int loop_depth = 1;
    bool has_best_of_n = false;
    int best_of_n = 1;
    bool has_messages = false;
    bool has_tools = false;
    bool has_multimodal = false;
    std::string prefix_key;
};

class JsonScanner {
public:
    explicit JsonScanner(std::string_view src) : s_(src) {}

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_string(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected '\"'");
        ++pos_;
        if (out) out->clear();
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("unescaped control character in string");
            if (c == '\\') {
                if (pos_ >= s_.size()) return fail("truncated escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': if (out) out->push_back('"'); break;
                    case '\\': if (out) out->push_back('\\'); break;
                    case '/': if (out) out->push_back('/'); break;
                    case 'b': if (out) out->push_back('\b'); break;
                    case 'f': if (out) out->push_back('\f'); break;
                    case 'n': if (out) out->push_back('\n'); break;
                    case 'r': if (out) out->push_back('\r'); break;
                    case 't': if (out) out->push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return fail("invalid \\uXXXX escape");
                        if (out) append_utf8(*out, cp);
                        break;
                    }
                    default:
                        return fail("invalid escape sequence");
                }
            } else {
                if (out) out->push_back(static_cast<char>(c));
            }
        }
        return fail("unterminated string");
    }

    bool skip_number(int64_t* out_int = nullptr, bool* is_int = nullptr) {
        const size_t start = pos_;
        if (is_int) *is_int = false;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return fail("invalid number");
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            return fail("invalid number");
        }
        bool frac_or_exp = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            frac_or_exp = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("invalid fraction");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            frac_or_exp = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("invalid exponent");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (!frac_or_exp && out_int) {
            std::string tmp(s_.substr(start, pos_ - start));
            char* endp = nullptr;
            errno = 0;
            long long v = std::strtoll(tmp.c_str(), &endp, 10);
            if (errno == 0 && endp && *endp == '\0') {
                *out_int = static_cast<int64_t>(v);
                if (is_int) *is_int = true;
            }
        }
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 128) return fail("JSON nesting too deep");
        skip_ws();
        if (pos_ >= s_.size()) return fail("unexpected end of JSON");
        char c = s_[pos_];
        if (c == '"') return parse_string(nullptr);
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skip_ws();
                if (!parse_string(nullptr)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':'");
                ++pos_;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (pos_ >= s_.size()) return fail("unterminated object");
                if (s_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                if (s_[pos_] != ',') return fail("expected ',' or '}'");
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (pos_ >= s_.size()) return fail("unterminated array");
                if (s_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                if (s_[pos_] != ',') return fail("expected ',' or ']'");
                ++pos_;
            }
        }
        if (c == 't') {
            if (s_.substr(pos_, 4) == "true") {
                pos_ += 4;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == 'f') {
            if (s_.substr(pos_, 5) == "false") {
                pos_ += 5;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == 'n') {
            if (s_.substr(pos_, 4) == "null") {
                pos_ += 4;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == '-' || (c >= '0' && c <= '9')) return skip_number();
        return fail("unexpected token");
    }

    size_t pos() const { return pos_; }
    size_t size() const { return s_.size(); }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    void advance() { if (pos_ < s_.size()) ++pos_; }
    const std::string& error() const { return err_; }

    bool fail(const char* msg) {
        if (err_.empty()) err_ = msg;
        return false;
    }

private:
    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char h = s_[pos_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(10 + h - 'a');
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(10 + h - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::string_view s_;
    size_t pos_ = 0;
    std::string err_;
};

bool parse_message_content_array(JsonScanner& sc, std::string& text_out, bool& multimodal, bool capture_text) {
    // Current char is '['
    sc.advance();
    sc.skip_ws();
    if (sc.peek() == ']') {
        sc.advance();
        return true;
    }
    while (true) {
        sc.skip_ws();
        if (sc.peek() == '{') {
            sc.advance();
            sc.skip_ws();
            std::string ptype;
            std::string ptext;
            if (sc.peek() != '}') {
                while (true) {
                    sc.skip_ws();
                    std::string pk;
                    if (!sc.parse_string(&pk)) return false;
                    sc.skip_ws();
                    if (sc.peek() != ':') return sc.fail("expected ':' in content part");
                    sc.advance();
                    sc.skip_ws();
                    if (pk == "type" && sc.peek() == '"') {
                        if (!sc.parse_string(&ptype)) return false;
                    } else if (pk == "text" && capture_text && sc.peek() == '"') {
                        if (!sc.parse_string(&ptext)) return false;
                    } else {
                        if (!sc.skip_value(3)) return false;
                    }
                    sc.skip_ws();
                    if (sc.peek() == '}') break;
                    if (sc.peek() != ',') return sc.fail("expected ',' or '}' in content part");
                    sc.advance();
                }
            }
            sc.advance();  // '}'
            if (ptype == "image_url" || ptype == "video_url" || ptype == "input_audio") {
                multimodal = true;
            }
            if (capture_text && ptype == "text") {
                if (!text_out.empty()) text_out.push_back(' ');
                text_out.append(ptext);
            }
        } else {
            if (!sc.skip_value(2)) return false;
        }
        sc.skip_ws();
        if (sc.peek() == ']') {
            sc.advance();
            return true;
        }
        if (sc.peek() != ',') return sc.fail("expected ',' or ']' in content array");
        sc.advance();
    }
}

bool parse_messages_array(JsonScanner& sc, std::vector<std::string>& prefix_parts, bool& multimodal) {
    if (sc.peek() != '[') return sc.fail("messages must be a list of objects");
    sc.advance();
    sc.skip_ws();
    if (sc.peek() == ']') {
        sc.advance();
        return true;
    }
    int msg_idx = 0;
    while (true) {
        sc.skip_ws();
        if (sc.peek() != '{') return sc.fail("messages must be a list of objects");
        sc.advance();
        sc.skip_ws();
        const bool capture = (msg_idx < 2);
        std::string role;
        std::string content;
        if (sc.peek() != '}') {
            while (true) {
                sc.skip_ws();
                std::string mk;
                if (!sc.parse_string(&mk)) return false;
                sc.skip_ws();
                if (sc.peek() != ':') return sc.fail("expected ':' in message");
                sc.advance();
                sc.skip_ws();
                if (mk == "role" && capture && sc.peek() == '"') {
                    if (!sc.parse_string(&role)) return false;
                } else if (mk == "content") {
                    if (sc.peek() == '"') {
                        if (!sc.parse_string(capture ? &content : nullptr)) return false;
                    } else if (sc.peek() == '[') {
                        if (!parse_message_content_array(sc, content, multimodal, capture)) return false;
                    } else {
                        if (!sc.skip_value(2)) return false;
                    }
                } else {
                    if (!sc.skip_value(2)) return false;
                }
                sc.skip_ws();
                if (sc.peek() == '}') break;
                if (sc.peek() != ',') return sc.fail("expected ',' or '}' in message");
                sc.advance();
            }
        }
        sc.advance();  // '}'
        if (capture) {
            std::string part = role;
            part.push_back(':');
            part.append(content.substr(0, 512));
            prefix_parts.push_back(std::move(part));
        }
        ++msg_idx;
        sc.skip_ws();
        if (sc.peek() == ']') {
            sc.advance();
            return true;
        }
        if (sc.peek() != ',') return sc.fail("expected ',' or ']' in messages");
        sc.advance();
    }
}

ParsedRequestJson parse_request_json(std::string_view raw) {
    ParsedRequestJson res;
    JsonScanner sc(raw);
    sc.skip_ws();
    if (sc.peek() != '{') {
        if (sc.skip_value(0)) {
            sc.skip_ws();
            if (sc.pos() == sc.size()) {
                res.error = "JSON body must be an object";
                return res;
            }
        }
        res.error = sc.error().empty() ? "invalid JSON" : ("invalid JSON: " + sc.error());
        return res;
    }
    sc.advance();
    sc.skip_ws();

    std::vector<std::string> prefix_parts;
    std::string prompt_str;

    if (sc.peek() != '}') {
        while (true) {
            sc.skip_ws();
            TopField tf;
            tf.raw_start = sc.pos();
            if (!sc.parse_string(&tf.key)) {
                res.error = "invalid JSON: " + sc.error();
                return res;
            }
            sc.skip_ws();
            if (sc.peek() != ':') {
                res.error = "invalid JSON: expected ':'";
                return res;
            }
            sc.advance();
            sc.skip_ws();

            if (tf.key == "model") {
                if (sc.peek() == '"') {
                    if (!sc.parse_string(&res.model)) {
                        res.error = "invalid JSON: " + sc.error();
                        return res;
                    }
                } else {
                    if (!sc.skip_value(1)) {
                        res.error = "invalid JSON: " + sc.error();
                        return res;
                    }
                }
            } else if (tf.key == "stream") {
                if (raw.substr(sc.pos(), 4) == "true") {
                    res.stream = true;
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                } else if (raw.substr(sc.pos(), 5) == "false") {
                    res.stream = false;
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                } else {
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                }
            } else if (tf.key == "loop_depth") {
                int64_t v = 1;
                bool is_int = false;
                if (sc.peek() == '-' || (sc.peek() >= '0' && sc.peek() <= '9')) {
                    if (!sc.skip_number(&v, &is_int)) { res.error = "invalid JSON: " + sc.error(); return res; }
                    if (is_int) {
                        res.has_loop_depth = true;
                        res.loop_depth = static_cast<int>(std::clamp<int64_t>(v, 1, 3));
                    }
                } else if (sc.peek() == '"') {
                    std::string sv;
                    if (!sc.parse_string(&sv)) { res.error = "invalid JSON: " + sc.error(); return res; }
                    try {
                        res.loop_depth = std::clamp(std::stoi(sv), 1, 3);
                        res.has_loop_depth = true;
                    } catch (...) {}
                } else {
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                }
            } else if (tf.key == "best_of_n") {
                int64_t v = 1;
                bool is_int = false;
                if (sc.peek() == '-' || (sc.peek() >= '0' && sc.peek() <= '9')) {
                    if (!sc.skip_number(&v, &is_int)) { res.error = "invalid JSON: " + sc.error(); return res; }
                    if (is_int) {
                        res.has_best_of_n = true;
                        res.best_of_n = static_cast<int>(std::clamp<int64_t>(v, 1, 4));
                    }
                } else if (sc.peek() == '"') {
                    std::string sv;
                    if (!sc.parse_string(&sv)) { res.error = "invalid JSON: " + sc.error(); return res; }
                    try {
                        res.best_of_n = std::clamp(std::stoi(sv), 1, 4);
                        res.has_best_of_n = true;
                    } catch (...) {}
                } else {
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                }
            } else if (tf.key == "messages") {
                if (raw.substr(sc.pos(), 4) == "null") {
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                } else {
                    res.has_messages = true;
                    if (!parse_messages_array(sc, prefix_parts, res.has_multimodal)) {
                        res.error = sc.error();
                        return res;
                    }
                }
            } else if (tf.key == "prompt") {
                if (sc.peek() == '"') {
                    if (!sc.parse_string(&prompt_str)) { res.error = "invalid JSON: " + sc.error(); return res; }
                } else {
                    const size_t ps = sc.pos();
                    if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                    prompt_str.assign(raw.substr(ps, std::min<size_t>(512, sc.pos() - ps)));
                }
            } else if (tf.key == "tools") {
                const size_t ts = sc.pos();
                if (!sc.skip_value(1)) { res.error = "invalid JSON: " + sc.error(); return res; }
                std::string_view tv = trim_ascii(raw.substr(ts, sc.pos() - ts));
                if (tv.size() > 2 && tv.front() == '[') res.has_tools = true;
            } else {
                if (!sc.skip_value(1)) {
                    res.error = "invalid JSON: " + sc.error();
                    return res;
                }
            }

            tf.raw_end = sc.pos();
            res.fields.push_back(std::move(tf));

            sc.skip_ws();
            if (sc.peek() == '}') break;
            if (sc.peek() != ',') {
                res.error = "invalid JSON: expected ',' or '}'";
                return res;
            }
            sc.advance();
        }
    }
    sc.advance();  // '}'
    sc.skip_ws();
    if (sc.pos() != sc.size()) {
        res.error = "invalid JSON: trailing data";
        return res;
    }

    if (!prefix_parts.empty()) {
        for (size_t i = 0; i < prefix_parts.size(); ++i) {
            if (i > 0) res.prefix_key.push_back('|');
            res.prefix_key.append(prefix_parts[i]);
        }
    } else {
        res.prefix_key = prompt_str.substr(0, 512);
    }

    res.ok = true;
    return res;
}

std::string rewrite_backend_body(std::string_view raw, const ParsedRequestJson& parsed, std::string_view backend_model) {
    std::string out;
    out.reserve(raw.size() + backend_model.size() + 32);
    out.push_back('{');
    bool first = true;
    bool wrote_model = false;
    for (const auto& f : parsed.fields) {
        if (f.key == "loop_depth" || f.key == "best_of_n") continue;
        if (!first) out.push_back(',');
        first = false;
        if (f.key == "model") {
            out.append("\"model\":");
            out.append(json_string(backend_model));
            wrote_model = true;
        } else {
            out.append(raw.data() + f.raw_start, f.raw_end - f.raw_start);
        }
    }
    if (!wrote_model) {
        if (!first) out.push_back(',');
        out.append("\"model\":");
        out.append(json_string(backend_model));
    }
    out.push_back('}');
    return out;
}

std::string normalize_model_name(std::string_view model) {
    model = trim_ascii(model);
    constexpr std::string_view kOllama = "ollama:";
    if (model.size() >= kOllama.size() && model.substr(0, kOllama.size()) == kOllama) {
        model.remove_prefix(kOllama.size());
    }
    return std::string(model);
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// ============================================================================
// URL Parsing & Keep-Alive Upstream Connection Pool
// ============================================================================
struct Endpoint {
    std::string raw_url;
    std::string host;
    uint16_t port = 80;
    std::string base_path;
    sockaddr_storage addr{};
    socklen_t addrlen = 0;
    bool resolved = false;
};

bool parse_url(std::string_view url, Endpoint& ep) {
    std::string u(trim_ascii(url));
    while (!u.empty() && u.back() == '/') u.pop_back();
    ep.raw_url = u;
    std::string_view sv = u;
    if (sv.rfind("http://", 0) == 0) {
        sv.remove_prefix(7);
        ep.port = 80;
    } else if (sv.rfind("https://", 0) == 0) {
        // Plain HTTP backend pool; https not expected on internal fabric
        return false;
    }
    size_t slash = sv.find('/');
    std::string_view hostport = (slash == std::string_view::npos) ? sv : sv.substr(0, slash);
    ep.base_path = (slash == std::string_view::npos) ? "" : std::string(sv.substr(slash));
    if (!hostport.empty() && hostport.front() == '[') {
        size_t rb = hostport.find(']');
        if (rb == std::string_view::npos) return false;
        ep.host = std::string(hostport.substr(1, rb - 1));
        if (rb + 1 < hostport.size() && hostport[rb + 1] == ':') {
            ep.port = static_cast<uint16_t>(std::stoi(std::string(hostport.substr(rb + 2))));
        }
    } else {
        size_t colon = hostport.rfind(':');
        if (colon != std::string_view::npos) {
            ep.host = std::string(hostport.substr(0, colon));
            ep.port = static_cast<uint16_t>(std::stoi(std::string(hostport.substr(colon + 1))));
        } else {
            ep.host = std::string(hostport);
        }
    }
    if (ep.host.empty()) return false;

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    std::string port_s = std::to_string(ep.port);
    if (getaddrinfo(ep.host.c_str(), port_s.c_str(), &hints, &res) == 0 && res != nullptr) {
        std::memcpy(&ep.addr, res->ai_addr, res->ai_addrlen);
        ep.addrlen = res->ai_addrlen;
        ep.resolved = true;
        freeaddrinfo(res);
    }
    return true;
}

bool resolve_endpoint(Endpoint& ep) {
    if (ep.resolved) return true;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    std::string port_s = std::to_string(ep.port);
    if (getaddrinfo(ep.host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) return false;
    std::memcpy(&ep.addr, res->ai_addr, res->ai_addrlen);
    ep.addrlen = res->ai_addrlen;
    ep.resolved = true;
    freeaddrinfo(res);
    return true;
}

struct Backend {
    std::string name;
    Endpoint ep;
    int inflight = 0;
    uint64_t total_requests = 0;
    uint64_t total_errors = 0;
    bool healthy = true;
    double last_health_ms = 0.0;
    double avg_latency_ms = 0.0;

    // LIFO keep-alive socket pool (lock-protected, O(1) push/pop)
    std::mutex pool_mu;
    std::vector<int> idle_fds;
    size_t max_pool = 256;

    ~Backend() {
        for (int fd : idle_fds) close(fd);
    }

    int acquire_pooled_fd() {
        std::lock_guard<std::mutex> lk(pool_mu);
        while (!idle_fds.empty()) {
            int fd = idle_fds.back();
            idle_fds.pop_back();
            // Quick non-blocking liveness probe: drop if peer closed OR sent unsolicited bytes while idle
            char probe = 0;
            ssize_t r = recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) {
                close(fd);
                continue;
            }
            return fd;
        }
        return -1;
    }

    void release_pooled_fd(int fd, bool reusable) {
        if (fd < 0) return;
        if (!reusable) {
            close(fd);
            return;
        }
        std::lock_guard<std::mutex> lk(pool_mu);
        if (idle_fds.size() >= max_pool) {
            close(fd);
            return;
        }
        idle_fds.push_back(fd);
    }
};

struct RouterConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_alias = "qwen4-35b-a3b";
    std::string backend_model = "Qwen4-35B-A3B-NVFP4-Q8PLE-Spark";
    int max_per_backend = 64;
    size_t pool_size = 256;
    int workers = 0;
    int timeout_ms = 3600000;
    std::string dream_state_dir;
    std::optional<Endpoint> orchestrator_ep;
};

struct RouterStats {
    std::atomic<uint64_t> d1_requests{0};
    std::atomic<uint64_t> anthropic_requests{0};
    std::atomic<uint64_t> orchestrated_requests{0};
    std::atomic<uint64_t> neural_loop_requests{0};
    std::atomic<uint64_t> dream_reloads{0};
    std::atomic<uint64_t> pool_hits{0};
    std::atomic<uint64_t> pool_misses{0};
    std::atomic<uint64_t> pool_retries{0};
    int64_t started_at = unix_now_s();
};

class RouterCore {
public:
    explicit RouterCore(RouterConfig cfg) : cfg_(std::move(cfg)) {}

    bool init(const std::vector<std::string>& primary_urls,
              const std::vector<std::string>& t2_urls,
              const std::vector<std::string>& t3_urls) {
        auto add_pool = [&](const std::vector<std::string>& urls,
                            std::vector<std::shared_ptr<Backend>>& dst,
                            const std::string& prefix) -> bool {
            for (size_t i = 0; i < urls.size(); ++i) {
                auto b = std::make_shared<Backend>();
                b->name = prefix + std::to_string(i + 1);
                b->max_pool = cfg_.pool_size;
                if (!parse_url(urls[i], b->ep)) return false;
                dst.push_back(std::move(b));
            }
            return true;
        };
        if (!add_pool(primary_urls, backends_, "worker-")) return false;
        if (!add_pool(t2_urls, loop_t2_, "loop-t2-")) return false;
        if (!add_pool(t3_urls, loop_t3_, "loop-t3-")) return false;
        if (backends_.empty()) return false;
        if (cfg_.orchestrator_ep) {
            orchestrator_ = std::make_shared<Backend>();
            orchestrator_->name = "orchestrator";
            orchestrator_->ep = *cfg_.orchestrator_ep;
            orchestrator_->max_pool = cfg_.pool_size;
        }
        reload_dream_state();
        return true;
    }

    struct DreamReloadResult {
        bool reloaded = false;
        size_t prefix_pins = 0;
        std::string error;
    };

    DreamReloadResult reload_dream_state() {
        DreamReloadResult res;
        if (cfg_.dream_state_dir.empty()) return res;
        std::string path = cfg_.dream_state_dir + "/drafter/router_hints.json";
        std::ifstream ifs(path);
        if (!ifs) return res;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string text = ss.str();

        // Parse simple `"prefix_pins": { "hex": idx, ... }` from router_hints.json
        std::unordered_map<std::string, size_t> pins;
        size_t pk = text.find("\"prefix_pins\"");
        if (pk != std::string::npos) {
            size_t ob = text.find('{', pk);
            if (ob != std::string::npos) {
                JsonScanner sc(std::string_view(text).substr(ob));
                sc.advance();  // '{'
                sc.skip_ws();
                if (sc.peek() != '}') {
                    while (true) {
                        sc.skip_ws();
                        std::string k;
                        if (!sc.parse_string(&k)) {
                            res.error = "invalid prefix_pins JSON";
                            return res;
                        }
                        sc.skip_ws();
                        if (sc.peek() != ':') {
                            res.error = "invalid prefix_pins JSON";
                            return res;
                        }
                        sc.advance();
                        sc.skip_ws();
                        int64_t idx = 0;
                        bool is_int = false;
                        if (!sc.skip_number(&idx, &is_int) || !is_int) {
                            res.error = "invalid prefix_pins value";
                            return res;
                        }
                        if (!backends_.empty()) {
                            size_t m = static_cast<size_t>((idx % static_cast<int64_t>(backends_.size()) +
                                                            static_cast<int64_t>(backends_.size())) %
                                                           static_cast<int64_t>(backends_.size()));
                            pins[k] = m;
                        }
                        sc.skip_ws();
                        if (sc.peek() == '}') break;
                        if (sc.peek() != ',') {
                            res.error = "invalid prefix_pins separator";
                            return res;
                        }
                        sc.advance();
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            prefix_pins_ = std::move(pins);
            res.prefix_pins = prefix_pins_.size();
        }
        stats_.dream_reloads.fetch_add(1, std::memory_order_relaxed);
        res.reloaded = true;
        return res;
    }

    // Exact consistent-hash prefix-aware selector with >=2 spillover and max_per_backend cap.
    std::shared_ptr<Backend> select_backend(const std::string& prefix_key, int pool_tier = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto& pool = (pool_tier == 3 && !loop_t3_.empty())   ? loop_t3_
                           : (pool_tier == 2 && !loop_t2_.empty()) ? loop_t2_
                                                                   : backends_;
        std::vector<std::shared_ptr<Backend>> healthy;
        healthy.reserve(pool.size());
        for (const auto& b : pool) {
            if (b->healthy) healthy.push_back(b);
        }
        if (healthy.empty()) healthy = pool;

        std::shared_ptr<Backend> chosen;
        if (healthy.size() == 1) {
            chosen = healthy[0];
        } else {
            auto dig = blake2b_64(prefix_key.data(), prefix_key.size());
            size_t h_idx = static_cast<size_t>(dig.be_value % pool.size());
            if (&pool == &backends_) {
                auto it = prefix_pins_.find(dig.hex);
                if (it != prefix_pins_.end() && it->second < pool.size()) {
                    h_idx = it->second;
                }
            }
            const auto& preferred = pool[h_idx];
            int min_inf = std::numeric_limits<int>::max();
            for (const auto& b : healthy) {
                if (b->inflight < min_inf) min_inf = b->inflight;
            }
            if (preferred->healthy &&
                preferred->inflight <= min_inf + 1 &&
                (preferred->inflight < cfg_.max_per_backend || preferred->inflight == min_inf)) {
                chosen = preferred;
            } else {
                chosen = healthy[0];
                for (size_t i = 1; i < healthy.size(); ++i) {
                    const auto& cand = healthy[i];
                    if (cand->inflight < chosen->inflight ||
                        (cand->inflight == chosen->inflight && cand->total_requests < chosen->total_requests)) {
                        chosen = cand;
                    }
                }
            }
        }
        chosen->inflight += 1;
        chosen->total_requests += 1;
        return chosen;
    }

    std::shared_ptr<Backend> acquire_orchestrator() {
        if (!orchestrator_) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        orchestrator_->inflight += 1;
        orchestrator_->total_requests += 1;
        return orchestrator_;
    }

    void release_backend(const std::shared_ptr<Backend>& b, bool ok, double lat_ms) {
        if (!b) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (b->inflight > 0) b->inflight -= 1;
        if (!ok) {
            b->total_errors += 1;
        } else {
            b->avg_latency_ms = (b->avg_latency_ms == 0.0) ? lat_ms : (0.85 * b->avg_latency_ms + 0.15 * lat_ms);
        }
    }

    static bool probe_health_once(Backend& b, int timeout_ms, double& out_ms) {
        auto t0 = Clock::now();
        if (!resolve_endpoint(b.ep)) {
            out_ms = elapsed_ms(t0);
            return false;
        }
        int fd = socket(b.ep.addr.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) {
            out_ms = elapsed_ms(t0);
            return false;
        }
        set_tcp_nodelay(fd);
        int rc = connect(fd, reinterpret_cast<const sockaddr*>(&b.ep.addr), b.ep.addrlen);
        if (rc < 0 && errno != EINPROGRESS) {
            close(fd);
            out_ms = elapsed_ms(t0);
            return false;
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        if (rc < 0) {
            if (poll(&pfd, 1, timeout_ms) <= 0) {
                close(fd);
                out_ms = elapsed_ms(t0);
                return false;
            }
            int so_err = 0;
            socklen_t sl = sizeof(so_err);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) < 0 || so_err != 0) {
                close(fd);
                out_ms = elapsed_ms(t0);
                return false;
            }
        }
        std::string req = "GET " + b.ep.base_path + "/health HTTP/1.1\r\nHost: " + b.ep.host +
                          "\r\nConnection: close\r\n\r\n";
        ssize_t w = send(fd, req.data(), req.size(), MSG_NOSIGNAL);
        if (w != static_cast<ssize_t>(req.size())) {
            close(fd);
            out_ms = elapsed_ms(t0);
            return false;
        }
        pfd.events = POLLIN;
        if (poll(&pfd, 1, timeout_ms) <= 0) {
            close(fd);
            out_ms = elapsed_ms(t0);
            return false;
        }
        char buf[256];
        ssize_t n = recv(fd, buf, sizeof(buf) - 1, 0);
        close(fd);
        out_ms = elapsed_ms(t0);
        if (n <= 0) return false;
        buf[n] = '\0';
        std::string_view sv(buf, static_cast<size_t>(n));
        return sv.find(" 200 ") != std::string_view::npos || sv.find(" 200\r") != std::string_view::npos;
    }

    void check_health_all(int timeout_ms = 1500) {
        for (auto& b : backends_) {
            double ms = 0.0;
            bool ok = probe_health_once(*b, timeout_ms, ms);
            std::lock_guard<std::mutex> lk(mu_);
            b->healthy = ok;
            b->last_health_ms = ms;
        }
    }

    std::string build_models_json() const {
        const int64_t now = unix_now_s();
        const std::string& base = cfg_.model_alias;
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        oss << "{\"id\":" << json_string(base) << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"loop_depth\":1},";
        oss << "{\"id\":" << json_string(base + "-loop") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"loop_depth\":2},";
        oss << "{\"id\":" << json_string(base + "-max") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"loop_depth\":2,\"thinking\":\"pass1+pass2\"},";
        oss << "{\"id\":" << json_string(base + "-auto") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"mode\":\"task_adaptive\"},";
        oss << "{\"id\":" << json_string(base + "-r5") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"loop_depth\":2,\"mode\":\"execution_verified\"},";
        oss << "{\"id\":" << json_string(base + "-best3") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"best_of_n\":3},";
        oss << "{\"id\":" << json_string(base + "-best4") << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"best_of_n\":4},";
        oss << "{\"id\":" << json_string(cfg_.backend_model) << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"bonellisystems\",\"loop_depth\":1}";
        if (!loop_t2_.empty()) {
            oss << ",{\"id\":" << json_string(base + "-loop-t2") << ",\"object\":\"model\",\"created\":" << now
                << ",\"owned_by\":\"bonellisystems\",\"neural_loop\":2}";
        }
        if (!loop_t3_.empty()) {
            oss << ",{\"id\":" << json_string(base + "-loop-t3") << ",\"object\":\"model\",\"created\":" << now
                << ",\"owned_by\":\"bonellisystems\",\"neural_loop\":3}";
        }
        oss << "]}";
        return oss.str();
    }

    std::string build_status_json(bool refresh_health) {
        if (refresh_health) check_health_all(1000);
        std::ostringstream oss;
        std::lock_guard<std::mutex> lk(mu_);
        oss << "{\"engine\":\"cpp20-epoll\""
            << ",\"model\":" << json_string(cfg_.model_alias)
            << ",\"loop_alias\":" << json_string(cfg_.model_alias + "-loop")
            << ",\"max_alias\":" << json_string(cfg_.model_alias + "-max")
            << ",\"max_per_backend\":" << cfg_.max_per_backend
            << ",\"backends\":[";
        for (size_t i = 0; i < backends_.size(); ++i) {
            const auto& b = backends_[i];
            if (i > 0) oss << ',';
            oss << "{\"name\":" << json_string(b->name)
                << ",\"url\":" << json_string(b->ep.raw_url)
                << ",\"healthy\":" << (b->healthy ? "true" : "false")
                << ",\"health_ms\":" << b->last_health_ms
                << ",\"inflight\":" << b->inflight
                << ",\"total_requests\":" << b->total_requests
                << ",\"total_errors\":" << b->total_errors
                << "}";
        }
        oss << "],\"stats\":{"
            << "\"d1_requests\":" << stats_.d1_requests.load(std::memory_order_relaxed)
            << ",\"anthropic_requests\":" << stats_.anthropic_requests.load(std::memory_order_relaxed)
            << ",\"orchestrated_requests\":" << stats_.orchestrated_requests.load(std::memory_order_relaxed)
            << ",\"neural_loop_requests\":" << stats_.neural_loop_requests.load(std::memory_order_relaxed)
            << ",\"dream_reloads\":" << stats_.dream_reloads.load(std::memory_order_relaxed)
            << ",\"pool_hits\":" << stats_.pool_hits.load(std::memory_order_relaxed)
            << ",\"pool_misses\":" << stats_.pool_misses.load(std::memory_order_relaxed)
            << ",\"pool_retries\":" << stats_.pool_retries.load(std::memory_order_relaxed)
            << ",\"started_at\":" << stats_.started_at
            << "},\"prefix_pins\":" << prefix_pins_.size()
            << "}";
        return oss.str();
    }

    const RouterConfig& cfg() const { return cfg_; }
    RouterStats& stats() { return stats_; }
    size_t backend_count() const { return backends_.size(); }
    bool has_t2() const { return !loop_t2_.empty(); }
    bool has_t3() const { return !loop_t3_.empty(); }
    bool has_orchestrator() const { return orchestrator_ != nullptr; }

private:
    RouterConfig cfg_;
    RouterStats stats_;
    mutable std::mutex mu_;
    std::vector<std::shared_ptr<Backend>> backends_;
    std::vector<std::shared_ptr<Backend>> loop_t2_;
    std::vector<std::shared_ptr<Backend>> loop_t3_;
    std::shared_ptr<Backend> orchestrator_;
    std::unordered_map<std::string, size_t> prefix_pins_;
};

// ============================================================================
// Incremental HTTP/1.1 Chunked Framing Scanner (for upstream reuse detection)
// ============================================================================
class ChunkedTracker {
public:
    enum class State { SizeLine, Data, DataCR, DataLF, Trailers, Done, Error };

    void reset() {
        state_ = State::SizeLine;
        cur_size_ = 0;
        has_hex_ = false;
        in_ext_ = false;
        line_len_ = 0;
    }

    // Feed raw chunked stream bytes; returns true once terminal 0-chunk + trailers complete.
    bool feed(const char* data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            char c = data[i];
            switch (state_) {
                case State::SizeLine:
                    if (c == '\r') {
                        // wait for \n
                    } else if (c == '\n') {
                        if (!has_hex_) {
                            state_ = State::Error;
                            return false;
                        }
                        if (cur_size_ == 0) {
                            state_ = State::Trailers;
                            line_len_ = 0;
                        } else {
                            state_ = State::Data;
                        }
                    } else if (c == ';') {
                        in_ext_ = true;
                    } else if (!in_ext_) {
                        uint64_t d = 0;
                        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
                        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + c - 'a');
                        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + c - 'A');
                        else if (c == ' ' || c == '\t') continue;
                        else {
                            state_ = State::Error;
                            return false;
                        }
                        cur_size_ = (cur_size_ << 4) | d;
                        has_hex_ = true;
                    }
                    break;
                case State::Data: {
                    size_t avail = n - i;
                    if (avail <= cur_size_) {
                        cur_size_ -= avail;
                        if (cur_size_ == 0) state_ = State::DataCR;
                        return false;
                    }
                    i += static_cast<size_t>(cur_size_) - 1;
                    cur_size_ = 0;
                    state_ = State::DataCR;
                    break;
                }
                case State::DataCR:
                    if (c == '\r') state_ = State::DataLF;
                    else if (c == '\n') {
                        cur_size_ = 0;
                        has_hex_ = false;
                        in_ext_ = false;
                        state_ = State::SizeLine;
                    } else {
                        state_ = State::Error;
                        return false;
                    }
                    break;
                case State::DataLF:
                    if (c == '\n') {
                        cur_size_ = 0;
                        has_hex_ = false;
                        in_ext_ = false;
                        state_ = State::SizeLine;
                    } else {
                        state_ = State::Error;
                        return false;
                    }
                    break;
                case State::Trailers:
                    if (c == '\r') {
                        // wait for \n
                    } else if (c == '\n') {
                        if (line_len_ == 0) {
                            state_ = State::Done;
                            return true;
                        }
                        line_len_ = 0;
                    } else {
                        ++line_len_;
                    }
                    break;
                case State::Done:
                    return true;
                case State::Error:
                    return false;
            }
        }
        return state_ == State::Done;
    }

    bool done() const { return state_ == State::Done; }
    bool error() const { return state_ == State::Error; }

private:
    State state_ = State::SizeLine;
    uint64_t cur_size_ = 0;
    bool has_hex_ = false;
    bool in_ext_ = false;
    size_t line_len_ = 0;
};

// ============================================================================
// Per-Connection Non-Blocking Epoll State Machine
// ============================================================================
enum class SessState {
    CliReadHdr,
    CliReadBody,
    UpConnect,
    UpSendReq,
    UpReadHdr,
    UpStreamBody,
    CliFlushAndNext,
    Closed
};

enum class UpFraming { ContentLength, Chunked, EofStream };

struct OutBuf {
    std::string data;
    size_t offset = 0;
    bool empty() const { return offset >= data.size(); }
    size_t remaining() const { return data.size() - offset; }
    const char* ptr() const { return data.data() + offset; }
    void append(std::string_view sv) { data.append(sv.data(), sv.size()); }
    void consume(size_t n) {
        offset += n;
        if (offset >= data.size()) {
            data.clear();
            offset = 0;
        } else if (offset > 65536 && offset * 2 >= data.size()) {
            data.erase(0, offset);
            offset = 0;
        }
    }
    void clear() {
        data.clear();
        offset = 0;
    }
};

struct Session {
    int cli_fd = -1;
    int up_fd = -1;
    SessState state = SessState::CliReadHdr;
    uint32_t cli_events = 0;
    uint32_t up_events = 0;

    // Client request parse state
    std::string cli_in;
    size_t cli_hdr_end = 0;
    std::string method;
    std::string raw_target;
    std::string req_path;
    bool cli_http11 = true;
    bool cli_keep_alive = true;
    bool cli_req_chunked = false;
    int64_t cli_content_length = 0;
    std::unordered_map<std::string, std::string> cli_headers;
    std::string cli_body;
    bool cli_body_done = false;

    // Client outbound buffer
    OutBuf cli_out;
    bool close_after_flush = false;

    // Upstream proxy state
    std::shared_ptr<Backend> backend;
    Clock::time_point req_start{};
    std::string up_req_buf;
    size_t up_req_off = 0;
    bool up_from_pool = false;
    bool up_retried = false;
    bool up_stream_req = false;

    std::string up_in;
    int up_status = 0;
    bool up_keep_alive = false;
    bool up_ok = false;
    UpFraming up_framing = UpFraming::EofStream;
    uint64_t up_clen_rem = 0;
    bool wrap_cli_chunked = false;
    ChunkedTracker up_chunked;
    bool up_paused = false;

    void reset_for_next_request() {
        cli_hdr_end = 0;
        method.clear();
        raw_target.clear();
        req_path.clear();
        cli_http11 = true;
        cli_keep_alive = true;
        cli_req_chunked = false;
        cli_content_length = 0;
        cli_headers.clear();
        cli_body.clear();
        cli_body_done = false;
        close_after_flush = false;
        backend.reset();
        up_req_buf.clear();
        up_req_off = 0;
        up_from_pool = false;
        up_retried = false;
        up_stream_req = false;
        up_in.clear();
        up_status = 0;
        up_keep_alive = false;
        up_ok = false;
        up_framing = UpFraming::EofStream;
        up_clen_rem = 0;
        wrap_cli_chunked = false;
        up_chunked.reset();
        up_paused = false;
        state = SessState::CliReadHdr;
    }
};

// Decode chunked request body from client if Transfer-Encoding: chunked was sent
enum class DecodeChunkStatus { NeedMore, Done, Error };

DecodeChunkStatus decode_client_chunked(std::string& in, size_t start_off, std::string& out_body, size_t& consumed_end) {
    size_t p = start_off;
    out_body.clear();
    while (true) {
        size_t crlf = in.find("\r\n", p);
        if (crlf == std::string::npos) return DecodeChunkStatus::NeedMore;
        std::string_view line(in.data() + p, crlf - p);
        size_t semi = line.find(';');
        if (semi != std::string_view::npos) line = line.substr(0, semi);
        line = trim_ascii(line);
        if (line.empty()) return DecodeChunkStatus::Error;
        uint64_t sz = 0;
        for (char c : line) {
            sz <<= 4;
            if (c >= '0' && c <= '9') sz |= static_cast<uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') sz |= static_cast<uint64_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') sz |= static_cast<uint64_t>(10 + c - 'A');
            else return DecodeChunkStatus::Error;
            if (sz > 64ULL * 1024 * 1024) return DecodeChunkStatus::Error;
        }
        p = crlf + 2;
        if (sz == 0) {
            // Expect final CRLF (or trailers ending in CRLFCRLF)
            if (in.size() < p + 2) return DecodeChunkStatus::NeedMore;
            if (in[p] == '\r' && in[p + 1] == '\n') {
                consumed_end = p + 2;
                return DecodeChunkStatus::Done;
            }
            size_t end_tr = in.find("\r\n\r\n", p);
            if (end_tr == std::string::npos) return DecodeChunkStatus::NeedMore;
            consumed_end = end_tr + 4;
            return DecodeChunkStatus::Done;
        }
        if (in.size() < p + sz + 2) return DecodeChunkStatus::NeedMore;
        out_body.append(in.data() + p, static_cast<size_t>(sz));
        p += static_cast<size_t>(sz);
        if (in[p] != '\r' || in[p + 1] != '\n') return DecodeChunkStatus::Error;
        p += 2;
    }
}

static constexpr size_t kMaxHeaderBytes = 64 * 1024;
static constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;
static constexpr size_t kBackpressureHigh = 256 * 1024;
static constexpr size_t kBackpressureLow = 64 * 1024;

class ReactorWorker {
public:
    explicit ReactorWorker(RouterCore& router) : router_(router) {
        ep_fd_ = epoll_create1(EPOLL_CLOEXEC);
        wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.fd = wake_fd_;
        epoll_ctl(ep_fd_, EPOLL_CTL_ADD, wake_fd_, &ev);
    }

    ~ReactorWorker() {
        stop();
        if (thread_.joinable()) thread_.join();
        for (auto& kv : sessions_) {
            close_session_raw(kv.second);
        }
        sessions_.clear();
        if (wake_fd_ >= 0) close(wake_fd_);
        if (ep_fd_ >= 0) close(ep_fd_);
    }

    void start() {
        thread_ = std::thread([this]() { run(); });
    }

    void stop() {
        uint64_t one = 1;
        ssize_t ignored = write(wake_fd_, &one, sizeof(one));
        (void)ignored;
    }

    void enqueue_client(int fd) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            pending_fds_.push_back(fd);
        }
        uint64_t one = 1;
        ssize_t ignored = write(wake_fd_, &one, sizeof(one));
        (void)ignored;
    }

private:
    void epoll_set(int fd, uint32_t& cur_events, uint32_t new_events, bool add) {
        if (!add && cur_events == new_events) return;
        epoll_event ev{};
        ev.events = new_events;
        ev.data.fd = fd;
        int op = add ? EPOLL_CTL_ADD : EPOLL_CTL_MOD;
        if (epoll_ctl(ep_fd_, op, fd, &ev) == 0) {
            cur_events = new_events;
        }
    }

    void epoll_del(int fd, uint32_t& cur_events) {
        if (fd >= 0 && cur_events != 0) {
            epoll_ctl(ep_fd_, EPOLL_CTL_DEL, fd, nullptr);
            cur_events = 0;
        }
    }

    void release_upstream(const std::shared_ptr<Session>& s, bool reusable, bool release_slot) {
        if (s->up_fd >= 0) {
            int ufd = s->up_fd;
            epoll_del(ufd, s->up_events);
            fd_map_.erase(ufd);
            s->up_fd = -1;
            if (s->backend) {
                s->backend->release_pooled_fd(ufd, reusable);
            } else {
                close(ufd);
            }
        }
        if (release_slot && s->backend) {
            router_.release_backend(s->backend, s->up_ok, elapsed_ms(s->req_start));
            s->backend.reset();
        }
    }

    void close_session_raw(const std::shared_ptr<Session>& s) {
        if (!s || s->state == SessState::Closed) return;
        s->state = SessState::Closed;
        // Never return an interrupted upstream socket to the pool
        release_upstream(s, false, true);
        if (s->cli_fd >= 0) {
            int cfd = s->cli_fd;
            epoll_del(cfd, s->cli_events);
            fd_map_.erase(cfd);
            sessions_.erase(cfd);
            s->cli_fd = -1;
            close(cfd);
        }
    }

    void send_json_response(const std::shared_ptr<Session>& s, int status, std::string_view reason,
                            std::string_view json_body, bool force_close = false) {
        const bool close_conn = force_close || !s->cli_keep_alive;
        s->close_after_flush = close_conn;
        std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + std::string(reason) +
                          "\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(json_body.size()) + "\r\nConnection: " +
                          (close_conn ? "close" : "keep-alive") + "\r\n\r\n";
        s->cli_out.append(hdr);
        s->cli_out.append(json_body);
        s->state = SessState::CliFlushAndNext;
        flush_client(s);
    }

    void send_error_json(const std::shared_ptr<Session>& s, int status, std::string_view reason,
                         std::string_view msg, std::string_view backend_name = "", bool force_close = false) {
        std::string body = "{\"error\":" + json_string(msg);
        if (!backend_name.empty()) {
            body += ",\"backend\":" + json_string(backend_name);
        }
        body.push_back('}');
        send_json_response(s, status, reason, body, force_close);
    }

    bool flush_client(const std::shared_ptr<Session>& s) {
        while (!s->cli_out.empty()) {
            ssize_t n = send(s->cli_fd, s->cli_out.ptr(), s->cli_out.remaining(), MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                s->cli_out.consume(static_cast<size_t>(n));
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                epoll_set(s->cli_fd, s->cli_events, EPOLLIN | EPOLLOUT | EPOLLRDHUP, false);
                return true;
            } else {
                close_session_raw(s);
                return false;
            }
        }
        // Client output buffer completely drained!
        if (s->up_paused && s->up_fd >= 0 && s->state == SessState::UpStreamBody &&
            s->cli_out.remaining() < kBackpressureLow) {
            s->up_paused = false;
            epoll_set(s->up_fd, s->up_events, EPOLLIN | EPOLLRDHUP, false);
        }
        if (s->state == SessState::CliFlushAndNext) {
            if (s->close_after_flush) {
                close_session_raw(s);
                return false;
            }
            // Keep-alive: transition cleanly back to reading next HTTP request
            s->reset_for_next_request();
            epoll_set(s->cli_fd, s->cli_events, EPOLLIN | EPOLLRDHUP, false);
            if (!s->cli_in.empty()) {
                process_client_input(s);
            }
            return true;
        }
        // Still streaming from upstream: no need for EPOLLOUT on client
        epoll_set(s->cli_fd, s->cli_events, EPOLLIN | EPOLLRDHUP, false);
        return true;
    }

    void append_chunked_piece(const std::shared_ptr<Session>& s, const char* data, size_t n) {
        if (n == 0) return;
        char hdr[32];
        int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", n);
        s->cli_out.append(std::string_view(hdr, static_cast<size_t>(hlen)));
        s->cli_out.append(std::string_view(data, n));
        s->cli_out.append("\r\n");
    }

    bool start_upstream_attempt(const std::shared_ptr<Session>& s, bool allow_pool) {
        if (!s->backend) return false;
        s->up_req_off = 0;
        s->up_in.clear();
        s->up_status = 0;
        s->up_keep_alive = false;
        s->up_ok = false;
        s->up_chunked.reset();
        s->up_paused = false;

        int fd = allow_pool ? s->backend->acquire_pooled_fd() : -1;
        if (fd >= 0) {
            router_.stats().pool_hits.fetch_add(1, std::memory_order_relaxed);
            s->up_fd = fd;
            s->up_from_pool = true;
            fd_map_[fd] = s;
            s->state = SessState::UpSendReq;
            epoll_set(fd, s->up_events, EPOLLOUT | EPOLLIN | EPOLLRDHUP, true);
            on_upstream_send(s);
            return true;
        }

        router_.stats().pool_misses.fetch_add(1, std::memory_order_relaxed);
        if (!resolve_endpoint(s->backend->ep)) {
            return false;
        }
        fd = socket(s->backend->ep.addr.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) return false;
        set_tcp_nodelay(fd);
        int rc = connect(fd, reinterpret_cast<const sockaddr*>(&s->backend->ep.addr), s->backend->ep.addrlen);
        if (rc < 0 && errno != EINPROGRESS) {
            close(fd);
            return false;
        }
        s->up_fd = fd;
        s->up_from_pool = false;
        fd_map_[fd] = s;
        if (rc == 0) {
            s->state = SessState::UpSendReq;
            epoll_set(fd, s->up_events, EPOLLOUT | EPOLLIN | EPOLLRDHUP, true);
            on_upstream_send(s);
        } else {
            s->state = SessState::UpConnect;
            epoll_set(fd, s->up_events, EPOLLOUT | EPOLLRDHUP, true);
        }
        return true;
    }

    void fail_upstream_before_headers(const std::shared_ptr<Session>& s, std::string_view detail) {
        // Transparent 1x retry if a pooled keep-alive socket died while idle
        if (s->up_from_pool && !s->up_retried) {
            s->up_retried = true;
            router_.stats().pool_retries.fetch_add(1, std::memory_order_relaxed);
            release_upstream(s, false, false);
            if (start_upstream_attempt(s, false)) return;
        }
        std::string bname = s->backend ? s->backend->name : "";
        release_upstream(s, false, true);
        send_error_json(s, 502, "Bad Gateway", "upstream error: " + std::string(detail), bname);
    }

    void dispatch_request(const std::shared_ptr<Session>& s) {
        if (s->method == "GET") {
            if (s->req_path == "/health") {
                std::string body = "{\"status\":\"ok\",\"backends\":" + std::to_string(router_.backend_count()) +
                                   ",\"engine\":\"cpp20-epoll\"}";
                send_json_response(s, 200, "OK", body);
                return;
            }
            if (s->req_path == "/v1/models") {
                send_json_response(s, 200, "OK", router_.build_models_json());
                return;
            }
            if (s->req_path == "/v1/cluster/status") {
                bool no_probe = (s->raw_target.find("fast=1") != std::string::npos);
                send_json_response(s, 200, "OK", router_.build_status_json(!no_probe));
                return;
            }
            send_error_json(s, 404, "Not Found", "not found: " + s->raw_target);
            return;
        }

        if (s->method != "POST") {
            send_error_json(s, 405, "Method Not Allowed", "method not allowed: " + s->method);
            return;
        }

        if (s->req_path == "/v1/dream/reload") {
            auto r = router_.reload_dream_state();
            std::string body = std::string("{\"reloaded\":") + (r.reloaded ? "true" : "false") +
                               ",\"prefix_pins\":" + std::to_string(r.prefix_pins);
            if (!r.error.empty()) body += ",\"error\":" + json_string(r.error);
            body.push_back('}');
            send_json_response(s, 200, "OK", body);
            return;
        }

        if (s->req_path != "/v1/chat/completions" &&
            s->req_path != "/v1/completions" &&
            s->req_path != "/v1/messages") {
            send_error_json(s, 404, "Not Found", "unsupported endpoint: " + s->req_path);
            return;
        }

        std::string_view body_sv = s->cli_body.empty() ? std::string_view("{}") : std::string_view(s->cli_body);
        ParsedRequestJson parsed = parse_request_json(body_sv);
        if (!parsed.ok) {
            send_error_json(s, 400, "Bad Request", parsed.error);
            return;
        }

        const std::string norm_model = normalize_model_name(parsed.model);
        const std::string& base_alias = router_.cfg().model_alias;
        s->up_stream_req = parsed.stream;

        // Check neural loop tier header / model suffix
        int neural_tier = 0;
        if (s->req_path == "/v1/chat/completions") {
            if (ends_with(norm_model, "-loop-t3") || norm_model == base_alias + "-loop-t3") {
                neural_tier = 3;
            } else if (ends_with(norm_model, "-loop-t2") || norm_model == base_alias + "-loop-t2") {
                neural_tier = 2;
            } else {
                auto it = s->cli_headers.find("x-qwen4-neural-loop");
                if (it != s->cli_headers.end()) {
                    if (it->second == "3") neural_tier = 3;
                    else if (it->second == "2") neural_tier = 2;
                }
            }
        }

        // Check multi-pass orchestrator delegation (-loop / -max / -best3 / -auto / loop_depth>=2 / best_of_n>=2)
        bool needs_orchestrator = false;
        if (s->req_path == "/v1/chat/completions" && neural_tier == 0) {
            int eff_loop = 1;
            if (parsed.has_loop_depth) {
                eff_loop = parsed.loop_depth;
            } else {
                auto it = s->cli_headers.find("x-qwen4-loop-depth");
                if (it != s->cli_headers.end()) {
                    try { eff_loop = std::clamp(std::stoi(it->second), 1, 3); } catch (...) {}
                } else if (ends_with(norm_model, "-loop") || norm_model == base_alias + "-loop" ||
                           ends_with(norm_model, "-max") || norm_model == base_alias + "-max" ||
                           ends_with(norm_model, "-r5") || norm_model == base_alias + "-r5") {
                    eff_loop = 2;
                }
            }
            int eff_bon = 1;
            if (parsed.has_best_of_n) {
                eff_bon = parsed.best_of_n;
            } else {
                auto it = s->cli_headers.find("x-qwen4-best-of-n");
                if (it != s->cli_headers.end()) {
                    try { eff_bon = std::clamp(std::stoi(it->second), 1, 4); } catch (...) {}
                } else if (ends_with(norm_model, "-best4") || norm_model == base_alias + "-best4") {
                    eff_bon = 4;
                } else if (ends_with(norm_model, "-best3") || norm_model == base_alias + "-best3") {
                    eff_bon = 3;
                }
            }
            bool is_auto = ends_with(norm_model, "-auto") || norm_model == base_alias + "-auto";
            bool wants_compact = false;
            {
                auto it = s->cli_headers.find("x-qwen4-compact-context");
                if (it != s->cli_headers.end()) {
                    std::string v = to_lower_ascii(trim_ascii(it->second));
                    wants_compact = (v == "1" || v == "true" || v == "yes" || v == "on");
                }
            }
            if (eff_loop >= 2 || eff_bon >= 2 || is_auto || wants_compact) {
                needs_orchestrator = true;
            }
        }

        std::string fwd_body;
        s->req_start = Clock::now();
        if (needs_orchestrator && router_.has_orchestrator()) {
            s->backend = router_.acquire_orchestrator();
            router_.stats().orchestrated_requests.fetch_add(1, std::memory_order_relaxed);
            fwd_body.assign(body_sv);
        } else {
            int tier = 0;
            if (neural_tier == 3 && router_.has_t3()) {
                tier = 3;
                router_.stats().neural_loop_requests.fetch_add(1, std::memory_order_relaxed);
            } else if (neural_tier == 2 && router_.has_t2()) {
                tier = 2;
                router_.stats().neural_loop_requests.fetch_add(1, std::memory_order_relaxed);
            } else {
                router_.stats().d1_requests.fetch_add(1, std::memory_order_relaxed);
                if (s->req_path == "/v1/messages") {
                    router_.stats().anthropic_requests.fetch_add(1, std::memory_order_relaxed);
                }
            }
            s->backend = router_.select_backend(parsed.prefix_key, tier);
            fwd_body = rewrite_backend_body(body_sv, parsed, router_.cfg().backend_model);
        }

        // Build upstream HTTP/1.1 request
        std::string up_path = s->backend->ep.base_path + s->req_path;
        std::ostringstream req;
        req << "POST " << up_path << " HTTP/1.1\r\n"
            << "Host: " << s->backend->ep.host << ":" << s->backend->ep.port << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << fwd_body.size() << "\r\n"
            << "Connection: keep-alive\r\n";
        if (s->req_path == "/v1/messages") {
            for (const char* hk : {"anthropic-version", "anthropic-beta", "x-api-key"}) {
                auto it = s->cli_headers.find(hk);
                if (it != s->cli_headers.end() && !it->second.empty()) {
                    req << hk << ": " << it->second << "\r\n";
                }
            }
        }
        if (needs_orchestrator && router_.has_orchestrator()) {
            for (const char* hk : {"x-qwen4-loop-depth", "x-qwen4-best-of-n", "x-qwen4-neural-loop"}) {
                auto it = s->cli_headers.find(hk);
                if (it != s->cli_headers.end() && !it->second.empty()) {
                    req << hk << ": " << it->second << "\r\n";
                }
            }
        }
        req << "\r\n";
        s->up_req_buf = req.str();
        s->up_req_buf.append(fwd_body);

        if (!start_upstream_attempt(s, true)) {
            std::string bname = s->backend ? s->backend->name : "";
            release_upstream(s, false, true);
            send_error_json(s, 502, "Bad Gateway", "upstream connection refused", bname);
        }
    }

    void process_client_input(const std::shared_ptr<Session>& s) {
        if (s->state == SessState::CliReadHdr) {
            size_t end_pos = s->cli_in.find("\r\n\r\n");
            if (end_pos == std::string::npos) {
                if (s->cli_in.size() > kMaxHeaderBytes) {
                    send_error_json(s, 431, "Request Header Fields Too Large", "headers too large", "", true);
                }
                return;
            }
            s->cli_hdr_end = end_pos + 4;
            std::string_view hdr_block(s->cli_in.data(), end_pos);
            size_t line_end = hdr_block.find("\r\n");
            std::string_view req_line = (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

            size_t sp1 = req_line.find(' ');
            size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
            if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
                send_error_json(s, 400, "Bad Request", "malformed HTTP request line", "", true);
                return;
            }
            s->method = std::string(req_line.substr(0, sp1));
            s->raw_target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
            std::string_view ver = req_line.substr(sp2 + 1);
            s->cli_http11 = (ver.find("1.1") != std::string_view::npos);
            s->cli_keep_alive = s->cli_http11;

            size_t qpos = s->raw_target.find('?');
            s->req_path = (qpos == std::string::npos) ? s->raw_target : s->raw_target.substr(0, qpos);

            // Parse headers
            s->cli_headers.clear();
            if (line_end != std::string_view::npos) {
                size_t p = line_end + 2;
                while (p < hdr_block.size()) {
                    size_t next = hdr_block.find("\r\n", p);
                    std::string_view ln = (next == std::string_view::npos) ? hdr_block.substr(p) : hdr_block.substr(p, next - p);
                    size_t col = ln.find(':');
                    if (col != std::string_view::npos) {
                        std::string k = to_lower_ascii(trim_ascii(ln.substr(0, col)));
                        std::string v = std::string(trim_ascii(ln.substr(col + 1)));
                        s->cli_headers[std::move(k)] = std::move(v);
                    }
                    if (next == std::string_view::npos) break;
                    p = next + 2;
                }
            }

            if (auto it = s->cli_headers.find("connection"); it != s->cli_headers.end()) {
                std::string cv = to_lower_ascii(it->second);
                if (cv.find("close") != std::string::npos) s->cli_keep_alive = false;
                else if (cv.find("keep-alive") != std::string::npos) s->cli_keep_alive = true;
            }

            if (auto it = s->cli_headers.find("transfer-encoding"); it != s->cli_headers.end()) {
                if (to_lower_ascii(it->second).find("chunked") != std::string::npos) {
                    s->cli_req_chunked = true;
                }
            }

            if (!s->cli_req_chunked) {
                if (auto it = s->cli_headers.find("content-length"); it != s->cli_headers.end()) {
                    std::string_view clv = trim_ascii(it->second);
                    if (!clv.empty()) {
                        char* endp = nullptr;
                        errno = 0;
                        std::string tmp(clv);
                        long long v = std::strtoll(tmp.c_str(), &endp, 10);
                        if (errno != 0 || !endp || *endp != '\0' || v < 0 ||
                            static_cast<uint64_t>(v) > kMaxBodyBytes) {
                            send_error_json(s, 400, "Bad Request", "invalid Content-Length", "", true);
                            return;
                        }
                        s->cli_content_length = static_cast<int64_t>(v);
                    }
                }
            }
            s->state = SessState::CliReadBody;
        }

        if (s->state == SessState::CliReadBody) {
            if (s->cli_req_chunked) {
                size_t consumed_end = 0;
                auto st = decode_client_chunked(s->cli_in, s->cli_hdr_end, s->cli_body, consumed_end);
                if (st == DecodeChunkStatus::NeedMore) return;
                if (st == DecodeChunkStatus::Error) {
                    send_error_json(s, 400, "Bad Request", "malformed chunked body", "", true);
                    return;
                }
                s->cli_in.erase(0, consumed_end);
                dispatch_request(s);
            } else {
                const size_t need = s->cli_hdr_end + static_cast<size_t>(s->cli_content_length);
                if (s->cli_in.size() < need) return;
                if (s->cli_content_length > 0) {
                    s->cli_body.assign(s->cli_in.data() + s->cli_hdr_end, static_cast<size_t>(s->cli_content_length));
                } else {
                    s->cli_body.clear();
                }
                s->cli_in.erase(0, need);
                dispatch_request(s);
            }
        }
    }

    void on_client_event(const std::shared_ptr<Session>& s, uint32_t ev) {
        if (ev & (EPOLLERR | EPOLLHUP)) {
            close_session_raw(s);
            return;
        }
        if (ev & EPOLLOUT) {
            if (!flush_client(s)) return;
        }
        if (ev & (EPOLLIN | EPOLLRDHUP)) {
            char buf[16384];
            while (true) {
                ssize_t n = recv(s->cli_fd, buf, sizeof(buf), MSG_DONTWAIT);
                if (n > 0) {
                    if (s->state == SessState::CliReadHdr || s->state == SessState::CliReadBody) {
                        s->cli_in.append(buf, static_cast<size_t>(n));
                        if (s->cli_in.size() > kMaxBodyBytes + kMaxHeaderBytes) {
                            send_error_json(s, 413, "Payload Too Large", "request body too large", "", true);
                            return;
                        }
                    }
                } else if (n == 0) {
                    // Client closed connection (including abrupt mid-SSE disconnect!)
                    close_session_raw(s);
                    return;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close_session_raw(s);
                    return;
                }
            }
            if (s->state == SessState::CliReadHdr || s->state == SessState::CliReadBody) {
                process_client_input(s);
            }
        }
    }

    void on_upstream_send(const std::shared_ptr<Session>& s) {
        while (s->up_req_off < s->up_req_buf.size()) {
            ssize_t n = send(s->up_fd, s->up_req_buf.data() + s->up_req_off,
                             s->up_req_buf.size() - s->up_req_off, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                s->up_req_off += static_cast<size_t>(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                epoll_set(s->up_fd, s->up_events, EPOLLOUT | EPOLLIN | EPOLLRDHUP, false);
                return;
            } else {
                fail_upstream_before_headers(s, std::strerror(errno));
                return;
            }
        }
        // Full request sent to upstream; wait for response headers
        s->state = SessState::UpReadHdr;
        epoll_set(s->up_fd, s->up_events, EPOLLIN | EPOLLRDHUP, false);
    }

    void finish_upstream_response(const std::shared_ptr<Session>& s, bool up_reusable) {
        if (s->wrap_cli_chunked) {
            s->cli_out.append("0\r\n\r\n");
            s->wrap_cli_chunked = false;
        }
        release_upstream(s, up_reusable, true);
        s->state = SessState::CliFlushAndNext;
        flush_client(s);
    }

    void forward_upstream_body_slice(const std::shared_ptr<Session>& s, const char* data, size_t n) {
        if (n == 0) return;
        if (s->up_framing == UpFraming::ContentLength) {
            size_t take = static_cast<size_t>(std::min<uint64_t>(n, s->up_clen_rem));
            s->cli_out.append(std::string_view(data, take));
            s->up_clen_rem -= take;
            if (!flush_client(s)) return;
            if (s->up_clen_rem == 0) {
                finish_upstream_response(s, s->up_keep_alive);
            }
        } else if (s->up_framing == UpFraming::Chunked) {
            s->cli_out.append(std::string_view(data, n));
            bool done = s->up_chunked.feed(data, n);
            if (!flush_client(s)) return;
            if (done) {
                finish_upstream_response(s, s->up_keep_alive);
            } else if (s->up_chunked.error()) {
                finish_upstream_response(s, false);
            }
        } else {
            // UpFraming::EofStream (e.g. HTTP/1.0 Basalt SSE)
            if (s->wrap_cli_chunked) {
                append_chunked_piece(s, data, n);
            } else {
                s->cli_out.append(std::string_view(data, n));
            }
            flush_client(s);
        }
        if (s->state == SessState::UpStreamBody && s->up_fd >= 0 &&
            s->cli_out.remaining() >= kBackpressureHigh && !s->up_paused) {
            s->up_paused = true;
            epoll_set(s->up_fd, s->up_events, EPOLLRDHUP, false);
        }
    }

    void parse_upstream_headers(const std::shared_ptr<Session>& s) {
        size_t end_pos = s->up_in.find("\r\n\r\n");
        if (end_pos == std::string::npos) {
            if (s->up_in.size() > kMaxHeaderBytes) {
                fail_upstream_before_headers(s, "upstream response headers too large");
            }
            return;
        }
        std::string_view hdr_block(s->up_in.data(), end_pos);
        size_t line_end = hdr_block.find("\r\n");
        std::string_view status_line = (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

        size_t sp1 = status_line.find(' ');
        if (sp1 == std::string_view::npos) {
            fail_upstream_before_headers(s, "malformed upstream status line");
            return;
        }
        std::string_view proto = status_line.substr(0, sp1);
        bool up_http11 = (proto.find("1.1") != std::string_view::npos);
        size_t sp2 = status_line.find(' ', sp1 + 1);
        std::string_view code_sv = (sp2 == std::string_view::npos) ? status_line.substr(sp1 + 1)
                                                                   : status_line.substr(sp1 + 1, sp2 - sp1 - 1);
        std::string_view reason_sv = (sp2 == std::string_view::npos) ? std::string_view("OK")
                                                                     : status_line.substr(sp2 + 1);
        s->up_status = std::atoi(std::string(code_sv).c_str());
        if (s->up_status < 100 || s->up_status > 599) {
            fail_upstream_before_headers(s, "invalid upstream HTTP status");
            return;
        }
        s->up_ok = (s->up_status == 200);
        s->up_keep_alive = up_http11;

        std::string content_type;
        bool has_clen = false;
        uint64_t clen = 0;
        bool has_chunked = false;
        std::vector<std::pair<std::string, std::string>> pass_headers;

        if (line_end != std::string_view::npos) {
            size_t p = line_end + 2;
            while (p < hdr_block.size()) {
                size_t next = hdr_block.find("\r\n", p);
                std::string_view ln = (next == std::string_view::npos) ? hdr_block.substr(p) : hdr_block.substr(p, next - p);
                size_t col = ln.find(':');
                if (col != std::string_view::npos) {
                    std::string k_orig = std::string(trim_ascii(ln.substr(0, col)));
                    std::string k = to_lower_ascii(k_orig);
                    std::string v = std::string(trim_ascii(ln.substr(col + 1)));
                    if (k == "content-type") {
                        content_type = v;
                    } else if (k == "content-length") {
                        has_clen = true;
                        clen = std::strtoull(v.c_str(), nullptr, 10);
                    } else if (k == "transfer-encoding") {
                        if (to_lower_ascii(v).find("chunked") != std::string::npos) has_chunked = true;
                    } else if (k == "connection") {
                        std::string lv = to_lower_ascii(v);
                        if (lv.find("close") != std::string::npos) s->up_keep_alive = false;
                        else if (lv.find("keep-alive") != std::string::npos) s->up_keep_alive = true;
                    } else if (k == "request-id" || k == "x-request-id" || k == "anthropic-ratelimit-requests-remaining") {
                        pass_headers.emplace_back(std::move(k_orig), std::move(v));
                    }
                }
                if (next == std::string_view::npos) break;
                p = next + 2;
            }
        }

        if (content_type.empty()) {
            content_type = s->up_stream_req ? "text/event-stream" : "application/json";
        }
        bool is_sse = s->up_stream_req || (to_lower_ascii(content_type).find("text/event-stream") != std::string::npos);

        // Determine upstream framing & client response framing
        std::ostringstream cli_hdr;
        cli_hdr << "HTTP/1.1 " << s->up_status << " " << reason_sv << "\r\n"
                << "Content-Type: " << content_type << "\r\n";
        if (s->backend) {
            cli_hdr << "X-Qwen4-Backend: " << s->backend->name << "\r\n";
        }
        if (is_sse) {
            cli_hdr << "Cache-Control: no-cache\r\n"
                    << "X-Accel-Buffering: no\r\n";
        }
        for (const auto& kv : pass_headers) {
            cli_hdr << kv.first << ": " << kv.second << "\r\n";
        }

        if (has_chunked) {
            s->up_framing = UpFraming::Chunked;
            s->wrap_cli_chunked = false;
            s->close_after_flush = !s->cli_keep_alive;
            cli_hdr << "Transfer-Encoding: chunked\r\n"
                    << "Connection: " << (s->close_after_flush ? "close" : "keep-alive") << "\r\n\r\n";
        } else if (has_clen) {
            s->up_framing = UpFraming::ContentLength;
            s->up_clen_rem = clen;
            s->wrap_cli_chunked = false;
            s->close_after_flush = !s->cli_keep_alive;
            cli_hdr << "Content-Length: " << clen << "\r\n"
                    << "Connection: " << (s->close_after_flush ? "close" : "keep-alive") << "\r\n\r\n";
        } else {
            // HTTP/1.0 or Connection: close streaming without Content-Length (e.g. Basalt SSE)
            s->up_framing = UpFraming::EofStream;
            s->up_keep_alive = false;
            if (s->cli_http11) {
                s->wrap_cli_chunked = true;
                s->close_after_flush = !s->cli_keep_alive;
                cli_hdr << "Transfer-Encoding: chunked\r\n"
                        << "Connection: " << (s->close_after_flush ? "close" : "keep-alive") << "\r\n\r\n";
            } else {
                s->wrap_cli_chunked = false;
                s->close_after_flush = true;
                cli_hdr << "Connection: close\r\n\r\n";
            }
        }

        s->cli_out.append(cli_hdr.str());
        s->state = SessState::UpStreamBody;

        const size_t body_off = end_pos + 4;
        const size_t body_avail = s->up_in.size() - body_off;
        if (s->up_framing == UpFraming::ContentLength && s->up_clen_rem == 0) {
            s->up_in.clear();
            finish_upstream_response(s, s->up_keep_alive);
            return;
        }
        if (body_avail > 0) {
            std::string initial(s->up_in.data() + body_off, body_avail);
            s->up_in.clear();
            forward_upstream_body_slice(s, initial.data(), initial.size());
        } else {
            s->up_in.clear();
            flush_client(s);
        }
    }

    void on_upstream_event(const std::shared_ptr<Session>& s, uint32_t ev) {
        if (s->state == SessState::UpConnect) {
            int so_err = 0;
            socklen_t sl = sizeof(so_err);
            if (getsockopt(s->up_fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) < 0 || so_err != 0) {
                fail_upstream_before_headers(s, std::strerror(so_err ? so_err : errno));
                return;
            }
            s->state = SessState::UpSendReq;
            on_upstream_send(s);
            return;
        }

        if (s->state == SessState::UpSendReq) {
            if (ev & (EPOLLERR | EPOLLHUP)) {
                fail_upstream_before_headers(s, "connection closed during send");
                return;
            }
            if (ev & EPOLLOUT) {
                on_upstream_send(s);
            }
            return;
        }

        if (s->state == SessState::UpReadHdr) {
            char buf[16384];
            while (s->state == SessState::UpReadHdr) {
                ssize_t n = recv(s->up_fd, buf, sizeof(buf), MSG_DONTWAIT);
                if (n > 0) {
                    s->up_in.append(buf, static_cast<size_t>(n));
                    parse_upstream_headers(s);
                } else if (n == 0) {
                    fail_upstream_before_headers(s, "remote closed before headers");
                    return;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    fail_upstream_before_headers(s, std::strerror(errno));
                    return;
                }
            }
            if (s->state == SessState::UpReadHdr && (ev & (EPOLLERR | EPOLLHUP | EPOLLRDHUP))) {
                fail_upstream_before_headers(s, "upstream hangup before headers");
                return;
            }
            if (s->state != SessState::UpStreamBody) return;
        }

        if (s->state == SessState::UpStreamBody) {
            char buf[32768];
            while (s->state == SessState::UpStreamBody && s->up_fd >= 0 && !s->up_paused) {
                ssize_t n = recv(s->up_fd, buf, sizeof(buf), MSG_DONTWAIT);
                if (n > 0) {
                    forward_upstream_body_slice(s, buf, static_cast<size_t>(n));
                } else if (n == 0) {
                    if (s->up_framing == UpFraming::EofStream) {
                        finish_upstream_response(s, false);
                    } else {
                        // Upstream closed prematurely during Content-Length / Chunked body
                        s->close_after_flush = true;
                        finish_upstream_response(s, false);
                    }
                    return;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    s->close_after_flush = true;
                    finish_upstream_response(s, false);
                    return;
                }
            }
            if (s->state == SessState::UpStreamBody && (ev & (EPOLLERR | EPOLLHUP))) {
                s->close_after_flush = true;
                finish_upstream_response(s, false);
            }
        }
    }

    void drain_new_clients() {
        uint64_t val = 0;
        while (read(wake_fd_, &val, sizeof(val)) > 0) {}

        std::vector<int> fds;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            fds.swap(pending_fds_);
        }
        for (int fd : fds) {
            set_nonblocking(fd);
            set_tcp_nodelay(fd);
            auto s = std::make_shared<Session>();
            s->cli_fd = fd;
            s->state = SessState::CliReadHdr;
            sessions_[fd] = s;
            fd_map_[fd] = s;
            epoll_set(fd, s->cli_events, EPOLLIN | EPOLLRDHUP, true);
        }
    }

    void run() {
        constexpr int kMaxEvents = 256;
        epoll_event events[kMaxEvents];
        while (!g_stop.load(std::memory_order_relaxed)) {
            int n = epoll_wait(ep_fd_, events, kMaxEvents, 250);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < n; ++i) {
                int fd = events[i].data.fd;
                uint32_t ev = events[i].events;
                if (fd == wake_fd_) {
                    drain_new_clients();
                    continue;
                }
                auto it = fd_map_.find(fd);
                if (it == fd_map_.end()) continue;
                auto s = it->second;
                if (s->state == SessState::Closed) continue;
                if (fd == s->cli_fd) {
                    on_client_event(s, ev);
                } else if (fd == s->up_fd) {
                    on_upstream_event(s, ev);
                }
            }
        }
    }

    RouterCore& router_;
    int ep_fd_ = -1;
    int wake_fd_ = -1;
    std::mutex q_mu_;
    std::vector<int> pending_fds_;
    std::unordered_map<int, std::shared_ptr<Session>> sessions_;
    std::unordered_map<int, std::shared_ptr<Session>> fd_map_;
    std::thread thread_;
};

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        std::string_view part = (comma == std::string::npos) ? std::string_view(s).substr(start)
                                                             : std::string_view(s).substr(start, comma - start);
        part = trim_ascii(part);
        if (!part.empty()) out.emplace_back(part);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

void raise_nofile_limit() {
    rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rlim_t target = std::min<rlim_t>(rl.rlim_max, 65536);
        if (rl.rlim_cur < target) {
            rl.rlim_cur = target;
            setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
}

int create_listen_socket(const std::string& host, uint16_t port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    const char* node = (host.empty() || host == "0.0.0.0") ? "0.0.0.0" : host.c_str();
    if (getaddrinfo(node, port_s.c_str(), &hints, &res) != 0 || !res) {
        return -1;
    }
    int fd = -1;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, p->ai_addr, p->ai_addrlen) == 0 && listen(fd, 1024) == 0) {
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --backends URL[,URL...] [options]\n"
              << "Options:\n"
              << "  --host HOST                  Bind address (default: 127.0.0.1)\n"
              << "  --port PORT                  Listen port (default: 8080)\n"
              << "  --backends URL[,URL...]      Comma-separated backend URLs (required)\n"
              << "  --max-per-backend N          Max concurrent slots per backend before spillover (default: 64)\n"
              << "  --pool-size N                Max idle keep-alive sockets per backend (default: 256)\n"
              << "  --workers N                  Number of epoll reactor threads (default: auto 4..8)\n"
              << "  --model-alias NAME           Public base model alias (default: env QWEN4_MODEL_ALIAS or qwen4-35b-a3b)\n"
              << "  --backend-model NAME         Backend model name (default: env QWEN4_BACKEND_MODEL)\n"
              << "  --loop-t2-backends URL,...   Optional co-resident T=2 neural loop backends\n"
              << "  --loop-t3-backends URL,...   Optional co-resident T=3 neural loop backends\n"
              << "  --fallback-py-url URL        Optional Python orchestrator URL for -loop/-max/-best3/-auto\n"
              << "  --orchestrator-url URL       Alias for --fallback-py-url\n"
              << "  --dream-state-dir DIR        Optional Dreaming Tier 1/2 state directory\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    raise_nofile_limit();

    RouterConfig cfg;
    if (const char* env_alias = std::getenv("QWEN4_MODEL_ALIAS"); env_alias && *env_alias) {
        cfg.model_alias = env_alias;
    }
    if (const char* env_bm = std::getenv("QWEN4_BACKEND_MODEL"); env_bm && *env_bm) {
        cfg.backend_model = env_bm;
    }

    std::string backends_arg;
    std::string t2_arg;
    std::string t3_arg;
    std::string orch_arg;

    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--host") cfg.host = need_val("--host");
        else if (a == "--port") cfg.port = static_cast<uint16_t>(std::stoi(need_val("--port")));
        else if (a == "--backends") backends_arg = need_val("--backends");
        else if (a == "--max-per-backend") cfg.max_per_backend = std::max(1, std::stoi(need_val("--max-per-backend")));
        else if (a == "--pool-size") cfg.pool_size = static_cast<size_t>(std::max(1, std::stoi(need_val("--pool-size"))));
        else if (a == "--workers") cfg.workers = std::max(1, std::stoi(need_val("--workers")));
        else if (a == "--model-alias") cfg.model_alias = need_val("--model-alias");
        else if (a == "--backend-model") cfg.backend_model = need_val("--backend-model");
        else if (a == "--loop-t2-backends") t2_arg = need_val("--loop-t2-backends");
        else if (a == "--loop-t3-backends") t3_arg = need_val("--loop-t3-backends");
        else if (a == "--fallback-py-url" || a == "--orchestrator-url") orch_arg = need_val("--fallback-py-url");
        else if (a == "--dream-state-dir") cfg.dream_state_dir = need_val("--dream-state-dir");
        else if (a == "--trace-dir") { (void)need_val("--trace-dir"); }  // CLI compatibility
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    auto backends = split_csv(backends_arg);
    if (backends.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (!orch_arg.empty()) {
        Endpoint oep;
        if (!parse_url(orch_arg, oep)) {
            std::cerr << "Invalid --fallback-py-url: " << orch_arg << "\n";
            return 2;
        }
        cfg.orchestrator_ep = std::move(oep);
    }

    if (cfg.workers <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        cfg.workers = static_cast<int>(std::clamp<unsigned>(hw > 0 ? hw / 2 : 4, 4, 8));
    }

    RouterCore router(cfg);
    if (!router.init(backends, split_csv(t2_arg), split_csv(t3_arg))) {
        std::cerr << "Failed to initialize backends\n";
        return 1;
    }
    router.check_health_all(1000);

    int listen_fd = create_listen_socket(cfg.host, cfg.port);
    if (listen_fd < 0) {
        std::cerr << "Failed to bind/listen on " << cfg.host << ":" << cfg.port
                  << " (" << std::strerror(errno) << ")\n";
        return 1;
    }

    std::vector<std::unique_ptr<ReactorWorker>> workers;
    workers.reserve(static_cast<size_t>(cfg.workers));
    for (int i = 0; i < cfg.workers; ++i) {
        workers.push_back(std::make_unique<ReactorWorker>(router));
        workers.back()->start();
    }

    std::cout << "qwen4_router_cpp (Zero-GIL C++20 epoll) listening on http://"
              << cfg.host << ":" << cfg.port
              << " -> " << backends.size() << " backend(s)"
              << " [workers=" << cfg.workers
              << ", max_per_backend=" << cfg.max_per_backend
              << ", pool=" << cfg.pool_size << "/backend]" << std::endl;

    int accept_ep = epoll_create1(EPOLL_CLOEXEC);
    epoll_event aev{};
    aev.events = EPOLLIN;
    aev.data.fd = listen_fd;
    epoll_ctl(accept_ep, EPOLL_CTL_ADD, listen_fd, &aev);

    size_t rr = 0;
    epoll_event evs[16];
    while (!g_stop.load(std::memory_order_relaxed)) {
        int n = epoll_wait(accept_ep, evs, 16, 250);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n > 0) {
            while (true) {
                sockaddr_storage cli_addr{};
                socklen_t cli_len = sizeof(cli_addr);
                int cfd = accept4(listen_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len,
                                  SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    break;
                }
                workers[rr % workers.size()]->enqueue_client(cfd);
                ++rr;
            }
        }
    }

    close(accept_ep);
    close(listen_fd);
    for (auto& w : workers) w->stop();
    workers.clear();
    return 0;
}
