// router_1p3d_policy.hpp — Zero-Dependency C++20 Disaggregated 1P+3D Prefill-Decode
// Routing Policy & Wire Coordination Module (ready to #include into qwen4_router_cpp).
//
// CLI Flags Contract:
//   --prefill-backends <url1,...>        Dedicated 1P Prefill Basalt node(s)
//   --decode-backends <url1,url2,url3>   Dedicated 3D Decode Basalt node(s)
//   --prefill-threshold-tokens <N>       Prompt token threshold for 1P->3D handoff (default 8192)
//   --rdma-daemon-map <idx=ip:port,...>  Optional RDMA daemon endpoints for 3D decode peers
//
// Routing Policy:
//   1. Short prompts (< threshold) OR no active 1P/3D split configured:
//      Stay on unified local DP path (0 ms RDMA handoff, full decode capacity).
//   2. Long prompts (>= threshold) when healthy 1P + 3D backends exist:
//      - Pick least-loaded healthy 1P prefill backend.
//      - Pick 3D decode backend using prefix-affinity (consistent hash) with >=2 inflight spillover,
//        respecting per-backend concurrency cap.
//      - Generate deterministic 64-bit session_id and return DisaggPlan:
//          Phase 1: Prefill + STATE_EXPORT on 1P -> dual-PF CX-7 RDMA push to selected 3D daemon
//          Phase 2: Stream SSE decode on 3D with header `X-Basalt-Rdma-Session: <hex16>`
//      - Fail-open: if all 1P nodes or RDMA transport are unhealthy, transparently fall back to
//        direct 3D local prefill so cluster availability never degrades.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4_router_1p3d {

struct PeerEndpoint {
    std::string url;               // e.g. "http://127.0.0.1:8091"
    std::string rdma_host;         // e.g. RoCEv2 / OOB control host
    uint16_t rdma_port = 18520;    // kv_rdma_daemon RDMA control port
    uint16_t ctrl_port = 18521;    // kv_rdma_daemon local HTTP control port
    int inflight = 0;
    int max_concurrency = 64;
    bool healthy = true;
    bool rdma_ready = true;
};

struct PolicyConfig {
    std::vector<PeerEndpoint> prefill_backends;
    std::vector<PeerEndpoint> decode_backends;
    uint64_t prefill_threshold_tokens = 8192;
    int spillover_delta = 2;              // matches qwen4_router_cpp >=2 inflight spillover
    bool require_active_decode = false;   // if true, only disaggregate when >=1 decode slot is busy
};

enum class RouteMode {
    kUnifiedDirect = 0,     // Standard DP path: prefill + decode on single backend
    kDisagg1P3D = 1,        // Phase 1 on 1P -> CX-7 RDMA handoff -> Phase 2 decode on 3D
    kFailOpenDirect = 2,    // Threshold met, but 1P/RDMA unhealthy -> fallback to 3D direct
};

struct RouteDecision {
    RouteMode mode = RouteMode::kUnifiedDirect;
    int prefill_idx = -1;       // index into prefill_backends (only for kDisagg1P3D)
    int decode_idx = -1;        // index into decode_backends
    uint64_t session_id = 0;    // 64-bit handoff session ID (for X-Basalt-Rdma-Session)
    uint64_t est_tokens = 0;
    std::string reason;
};

inline std::vector<std::string> split_csv(std::string_view sv) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= sv.size()) {
        size_t comma = sv.find(',', pos);
        std::string_view part = (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
        while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
        while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
        if (!part.empty()) out.emplace_back(part);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

// Fast prompt token estimator when tokenizer count is not pre-supplied (~3.5 chars/token)
inline uint64_t estimate_prompt_tokens(uint64_t explicit_tokens, size_t prompt_utf8_bytes) {
    if (explicit_tokens > 0) return explicit_tokens;
    return (static_cast<uint64_t>(prompt_utf8_bytes) * 10ULL + 34ULL) / 35ULL;
}

inline std::string format_session_id_hex(uint64_t sid) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(sid));
    return std::string(buf, 16);
}

class Router1P3DPolicy {
public:
    explicit Router1P3DPolicy(PolicyConfig cfg = {}) : cfg_(std::move(cfg)) {}

    bool enabled() const {
        return !cfg_.prefill_backends.empty() && !cfg_.decode_backends.empty();
    }

    const PolicyConfig& config() const { return cfg_; }
    PolicyConfig& mutable_config() { return cfg_; }

    // Parse CLI arguments compatible with qwen4_router_cpp argv loop.
    // Returns true if the argument at index `i` was consumed (advancing `i` if it took a value).
    bool parse_cli_arg(int argc, char** argv, int& i) {
        std::string_view a = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--prefill-backends") {
            cfg_.prefill_backends.clear();
            for (const auto& u : split_csv(next_val())) {
                PeerEndpoint p{};
                p.url = u;
                cfg_.prefill_backends.push_back(std::move(p));
            }
            return true;
        }
        if (a == "--decode-backends") {
            cfg_.decode_backends.clear();
            for (const auto& u : split_csv(next_val())) {
                PeerEndpoint p{};
                p.url = u;
                cfg_.decode_backends.push_back(std::move(p));
            }
            return true;
        }
        if (a == "--prefill-threshold-tokens") {
            std::string v = next_val();
            if (!v.empty()) cfg_.prefill_threshold_tokens = std::strtoull(v.c_str(), nullptr, 10);
            return true;
        }
        if (a == "--disagg-only-when-busy") {
            cfg_.require_active_decode = true;
            return true;
        }
        if (a == "--rdma-daemon-map") {
            // Format: "0=10.0.0.1:18520:18521,1=10.0.0.2:18520:18521"
            for (const auto& item : split_csv(next_val())) {
                auto eq = item.find('=');
                if (eq == std::string::npos) continue;
                size_t idx = std::strtoull(item.substr(0, eq).c_str(), nullptr, 10);
                if (idx >= cfg_.decode_backends.size()) continue;
                std::string spec = item.substr(eq + 1);
                auto c1 = spec.find(':');
                if (c1 == std::string::npos) {
                    cfg_.decode_backends[idx].rdma_host = spec;
                } else {
                    cfg_.decode_backends[idx].rdma_host = spec.substr(0, c1);
                    auto c2 = spec.find(':', c1 + 1);
                    if (c2 == std::string::npos) {
                        cfg_.decode_backends[idx].rdma_port = static_cast<uint16_t>(std::stoi(spec.substr(c1 + 1)));
                    } else {
                        cfg_.decode_backends[idx].rdma_port = static_cast<uint16_t>(std::stoi(spec.substr(c1 + 1, c2 - c1 - 1)));
                        cfg_.decode_backends[idx].ctrl_port = static_cast<uint16_t>(std::stoi(spec.substr(c2 + 1)));
                    }
                }
            }
            return true;
        }
        return false;
    }

    // Pick decode backend using prefix-hash affinity with least-loaded spillover.
    int select_decode_backend(uint64_t prefix_hash, bool require_rdma) const {
        if (cfg_.decode_backends.empty()) return -1;
        const size_t n = cfg_.decode_backends.size();
        const int home = static_cast<int>(prefix_hash % n);

        int best_any = -1;
        int best_load = std::numeric_limits<int>::max();
        for (size_t i = 0; i < n; ++i) {
            const auto& b = cfg_.decode_backends[i];
            if (!b.healthy) continue;
            if (require_rdma && !b.rdma_ready) continue;
            if (b.inflight >= b.max_concurrency) continue;
            if (b.inflight < best_load) {
                best_load = b.inflight;
                best_any = static_cast<int>(i);
            }
        }
        if (best_any < 0) return -1;

        const auto& hb = cfg_.decode_backends[static_cast<size_t>(home)];
        const bool home_ok = hb.healthy && (!require_rdma || hb.rdma_ready) && (hb.inflight < hb.max_concurrency);
        if (home_ok && (hb.inflight - best_load) < cfg_.spillover_delta) {
            return home;
        }
        return best_any;
    }

    int select_prefill_backend() const {
        int best = -1;
        int best_load = std::numeric_limits<int>::max();
        for (size_t i = 0; i < cfg_.prefill_backends.size(); ++i) {
            const auto& b = cfg_.prefill_backends[i];
            if (!b.healthy || !b.rdma_ready) continue;
            if (b.inflight >= b.max_concurrency) continue;
            if (b.inflight < best_load) {
                best_load = b.inflight;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    RouteDecision decide(uint64_t prefix_hash, uint64_t explicit_prompt_tokens,
                         size_t prompt_utf8_bytes, bool has_warm_decode_hit = false) {
        RouteDecision d{};
        d.est_tokens = estimate_prompt_tokens(explicit_prompt_tokens, prompt_utf8_bytes);

        if (!enabled()) {
            d.mode = RouteMode::kUnifiedDirect;
            d.decode_idx = select_decode_backend(prefix_hash, false);
            d.reason = "1p3d_not_configured";
            return d;
        }

        // If decode pool already holds a warm KV prefix hit for this conversation, skip 1P handoff!
        if (has_warm_decode_hit) {
            d.mode = RouteMode::kUnifiedDirect;
            d.decode_idx = select_decode_backend(prefix_hash, false);
            d.reason = "warm_decode_prefix_hit";
            return d;
        }

        if (d.est_tokens < cfg_.prefill_threshold_tokens) {
            d.mode = RouteMode::kUnifiedDirect;
            d.decode_idx = select_decode_backend(prefix_hash, false);
            d.reason = "below_prefill_threshold";
            return d;
        }

        if (cfg_.require_active_decode) {
            int total_decode_inflight = 0;
            for (const auto& b : cfg_.decode_backends) total_decode_inflight += b.inflight;
            if (total_decode_inflight == 0) {
                d.mode = RouteMode::kUnifiedDirect;
                d.decode_idx = select_decode_backend(prefix_hash, false);
                d.reason = "decode_pool_idle_direct_ok";
                return d;
            }
        }

        int p_idx = select_prefill_backend();
        int d_idx = select_decode_backend(prefix_hash, true);
        if (p_idx < 0 || d_idx < 0) {
            d.mode = RouteMode::kFailOpenDirect;
            d.decode_idx = select_decode_backend(prefix_hash, false);
            d.reason = (p_idx < 0) ? "prefill_pool_unhealthy_fail_open" : "decode_rdma_unready_fail_open";
            return d;
        }

        uint64_t seq = next_session_seq_.fetch_add(1, std::memory_order_relaxed);
        d.mode = RouteMode::kDisagg1P3D;
        d.prefill_idx = p_idx;
        d.decode_idx = d_idx;
        d.session_id = (prefix_hash & 0xFFFFFFFF00000000ULL) ^ (seq * 0x9e3779b97f4a7c15ULL);
        if (d.session_id == 0) d.session_id = seq;
        d.reason = "disagg_1p3d_rdma";
        return d;
    }

    // Build Phase-1 JSON request payload for the 1P Prefill node's internal export endpoint.
    std::string build_phase1_export_json(const RouteDecision& d, uint64_t prefix_hash,
                                         std::string_view kv_dtype = "fp16") const {
        if (d.mode != RouteMode::kDisagg1P3D || d.decode_idx < 0) return "{}";
        const auto& dec = cfg_.decode_backends[static_cast<size_t>(d.decode_idx)];
        std::ostringstream os;
        os << "{\"session_id\":\"" << format_session_id_hex(d.session_id) << "\","
           << "\"prefix_hash\":\"" << format_session_id_hex(prefix_hash) << "\","
           << "\"kv_dtype\":\"" << kv_dtype << "\","
           << "\"target_decode_url\":\"" << dec.url << "\","
           << "\"target_rdma_host\":\"" << dec.rdma_host << "\","
           << "\"target_rdma_port\":" << dec.rdma_port << "}";
        return os.str();
    }

    // Build Phase-2 HTTP header injected into the 3D Decode request.
    static std::string build_phase2_header(uint64_t session_id) {
        return "X-Basalt-Rdma-Session: " + format_session_id_hex(session_id) + "\r\n";
    }

private:
    PolicyConfig cfg_;
    std::atomic<uint64_t> next_session_seq_{1};
};

}  // namespace qwen4_router_1p3d
