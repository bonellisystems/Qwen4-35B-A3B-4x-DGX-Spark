// bench_sse_256.cpp — Zero-GIL C++20 256-Stream Concurrent SSE Microbenchmark & Epoll Mock Upstream.
//
// Zero external dependencies (Linux POSIX + C++20 stdlib).
// Build: g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -pthread -o bench_sse_256 bench_sse_256.cpp
//
// Usage:
//   1) Mock upstream (4 ports, HTTP/1.1 keep-alive chunked SSE):
//      ./bench_sse_256 --mode mock --ports 19001,19002,19003,19004 --chunks 64 --interval-ms 5
//   2) Client benchmark (256 concurrent streams against Python or C++20 router):
//      ./bench_sse_256 --mode bench --host 127.0.0.1 --port 8082 --streams 256 --chunks 64 --router-pid <PID>

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/timerfd.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
std::atomic<bool> g_stop{false};

void on_sig(int) { g_stop.store(true, std::memory_order_relaxed); }

void set_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double k = (static_cast<double>(v.size()) - 1.0) * (p / 100.0);
    size_t f = static_cast<size_t>(std::floor(k));
    size_t c = std::min(f + 1, v.size() - 1);
    return v[f] + (v[c] - v[f]) * (k - static_cast<double>(f));
}

struct ProcSample {
    double cpu_s = 0.0;
    double rss_mib = 0.0;
    bool ok = false;
};

ProcSample sample_proc(pid_t pid) {
    ProcSample s;
    if (pid <= 0) return s;
    std::ifstream st("/proc/" + std::to_string(pid) + "/stat");
    if (!st) return s;
    std::string line;
    std::getline(st, line);
    size_t rp = line.rfind(')');
    if (rp == std::string::npos) return s;
    std::istringstream iss(line.substr(rp + 2));
    std::string tok;
    uint64_t utime = 0, stime = 0;
    // Field 3 is state (index 0 after ')'), utime is field 14 (index 11), stime is field 15 (index 12)
    for (int i = 0; i <= 12; ++i) {
        if (!(iss >> tok)) return s;
        if (i == 11) utime = std::strtoull(tok.c_str(), nullptr, 10);
        if (i == 12) stime = std::strtoull(tok.c_str(), nullptr, 10);
    }
    long ticks = sysconf(_SC_CLK_TCK);
    s.cpu_s = static_cast<double>(utime + stime) / static_cast<double>(ticks > 0 ? ticks : 100);

    std::ifstream sm("/proc/" + std::to_string(pid) + "/status");
    while (std::getline(sm, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream ls(line.substr(6));
            double kb = 0.0;
            ls >> kb;
            s.rss_mib = kb / 1024.0;
            break;
        }
    }
    s.ok = true;
    return s;
}

// ============================================================================
// High-Speed Epoll Mock SSE Upstream Server (1 thread per port, zero GIL)
// ============================================================================
void run_mock_port(uint16_t port, int chunks, int interval_ms) {
    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(lfd, 1024) != 0) {
        std::cerr << "Mock bind failed on port " << port << ": " << std::strerror(errno) << "\n";
        close(lfd);
        return;
    }

    int ep = epoll_create1(EPOLL_CLOEXEC);
    epoll_event lev{};
    lev.events = EPOLLIN;
    lev.data.fd = lfd;
    epoll_ctl(ep, EPOLL_CTL_ADD, lfd, &lev);

    // Pre-build chunked SSE frame once
    std::string sse_evt = "data: {\"id\":\"cmpl-bench\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok \"}}]}\n\n";
    char chdr[32];
    std::snprintf(chdr, sizeof(chdr), "%zx\r\n", sse_evt.size());
    std::string chunk_frame = std::string(chdr) + sse_evt + "\r\n";

    std::string done_evt = "data: [DONE]\n\n";
    std::snprintf(chdr, sizeof(chdr), "%zx\r\n", done_evt.size());
    std::string done_frame = std::string(chdr) + done_evt + "\r\n0\r\n\r\n";

    const std::string sse_resp_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: keep-alive\r\n\r\n";

    const std::string health_resp =
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";

    struct Conn {
        int fd = -1;
        std::string in;
        std::string out;
        size_t out_off = 0;
        bool streaming = false;
        int sent_chunks = 0;
        Clock::time_point next_send{};
        bool close_when_done = false;
    };

    std::unordered_map<int, Conn> conns;
    auto close_conn = [&](int fd) {
        epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
        close(fd);
        conns.erase(fd);
    };

    auto try_flush = [&](Conn& c) -> bool {
        while (c.out_off < c.out.size()) {
            ssize_t n = send(c.fd, c.out.data() + c.out_off, c.out.size() - c.out_off, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                c.out_off += static_cast<size_t>(n);
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                epoll_event ev{};
                ev.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP;
                ev.data.fd = c.fd;
                epoll_ctl(ep, EPOLL_CTL_MOD, c.fd, &ev);
                return true;
            } else {
                return false;
            }
        }
        c.out.clear();
        c.out_off = 0;
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP;
        ev.data.fd = c.fd;
        epoll_ctl(ep, EPOLL_CTL_MOD, c.fd, &ev);
        return true;
    };

    epoll_event evs[256];
    while (!g_stop.load(std::memory_order_relaxed)) {
        int wait_ms = (interval_ms > 0) ? 1 : 50;
        int n = epoll_wait(ep, evs, 256, wait_ms);
        for (int i = 0; i < n; ++i) {
            int fd = evs[i].data.fd;
            uint32_t ev = evs[i].events;
            if (fd == lfd) {
                while (true) {
                    int cfd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                    if (cfd < 0) break;
                    set_nodelay(cfd);
                    Conn c;
                    c.fd = cfd;
                    conns[cfd] = std::move(c);
                    epoll_event cev{};
                    cev.events = EPOLLIN | EPOLLRDHUP;
                    cev.data.fd = cfd;
                    epoll_ctl(ep, EPOLL_CTL_ADD, cfd, &cev);
                }
                continue;
            }
            auto it = conns.find(fd);
            if (it == conns.end()) continue;
            Conn& c = it->second;
            if (ev & (EPOLLERR | EPOLLHUP)) {
                close_conn(fd);
                continue;
            }
            if (ev & EPOLLOUT) {
                if (!try_flush(c)) {
                    close_conn(fd);
                    continue;
                }
                if (c.out.empty() && c.close_when_done && !c.streaming) {
                    close_conn(fd);
                    continue;
                }
            }
            if (ev & (EPOLLIN | EPOLLRDHUP)) {
                char buf[8192];
                bool dead = false;
                while (true) {
                    ssize_t r = recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
                    if (r > 0) c.in.append(buf, static_cast<size_t>(r));
                    else if (r == 0) { dead = true; break; }
                    else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        dead = true;
                        break;
                    }
                }
                if (dead) {
                    close_conn(fd);
                    continue;
                }
                // Check complete HTTP request
                while (!c.streaming) {
                    size_t he = c.in.find("\r\n\r\n");
                    if (he == std::string::npos) break;
                    std::string_view hdr(c.in.data(), he);
                    if (hdr.rfind("GET /health", 0) == 0) {
                        c.in.erase(0, he + 4);
                        c.out.append(health_resp);
                        c.close_when_done = true;
                        if (!try_flush(c) || c.out.empty()) {
                            close_conn(fd);
                        }
                        break;
                    }
                    // Find Content-Length
                    size_t clen = 0;
                    size_t clp = hdr.find("Content-Length:");
                    if (clp == std::string_view::npos) clp = hdr.find("content-length:");
                    if (clp != std::string_view::npos) {
                        clen = std::strtoull(hdr.data() + clp + 15, nullptr, 10);
                    }
                    if (c.in.size() < he + 4 + clen) break;
                    c.in.erase(0, he + 4 + clen);
                    c.out.append(sse_resp_hdr);
                    c.streaming = true;
                    c.sent_chunks = 0;
                    c.next_send = Clock::now();
                    if (interval_ms <= 0) {
                        for (int k = 0; k < chunks; ++k) c.out.append(chunk_frame);
                        c.out.append(done_frame);
                        c.streaming = false;
                        c.sent_chunks = chunks;
                        if (!try_flush(c)) {
                            close_conn(fd);
                            break;
                        }
                    } else {
                        c.out.append(chunk_frame);
                        c.sent_chunks = 1;
                        c.next_send = Clock::now() + std::chrono::milliseconds(interval_ms);
                        if (!try_flush(c)) {
                            close_conn(fd);
                            break;
                        }
                    }
                }
            }
        }
        // Drive paced SSE streams
        if (interval_ms > 0) {
            auto now = Clock::now();
            std::vector<int> dead_fds;
            for (auto& kv : conns) {
                Conn& c = kv.second;
                if (!c.streaming || !c.out.empty()) continue;
                if (now >= c.next_send) {
                    if (c.sent_chunks < chunks) {
                        c.out.append(chunk_frame);
                        c.sent_chunks += 1;
                        c.next_send += std::chrono::milliseconds(interval_ms);
                    }
                    if (c.sent_chunks >= chunks) {
                        c.out.append(done_frame);
                        c.streaming = false;
                    }
                    if (!try_flush(c)) dead_fds.push_back(kv.first);
                }
            }
            for (int dfd : dead_fds) close_conn(dfd);
        }
    }
    for (auto& kv : conns) close(kv.first);
    close(ep);
    close(lfd);
}

// ============================================================================
// High-Speed Epoll 256-Stream SSE Client Benchmark (Zero GIL on client side!)
// ============================================================================
struct StreamMetrics {
    bool ok = false;
    double ttfb_ms = 0.0;
    int chunks = 0;
    std::vector<double> gaps_ms;
};

int run_client_bench(const std::string& host, uint16_t port, int streams, int expected_chunks,
                     double target_interval_ms, pid_t router_pid, const std::string& label) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Invalid host IP: " << host << "\n";
        return 1;
    }

    int ep = epoll_create1(EPOLL_CLOEXEC);
    struct Cli {
        int fd = -1;
        int id = 0;
        std::string req;
        size_t req_off = 0;
        bool connected = false;
        bool sent = false;
        std::string in;
        bool hdr_done = false;
        size_t scan_pos = 0;
        Clock::time_point t_start{};
        Clock::time_point last_evt{};
        bool got_first = false;
        bool done = false;
        StreamMetrics m;
    };

    std::vector<Cli> clis(static_cast<size_t>(streams));
    std::unordered_map<int, int> fd_to_idx;

    ProcSample ps0 = sample_proc(router_pid);
    auto wall_t0 = Clock::now();

    for (int i = 0; i < streams; ++i) {
        Cli& c = clis[static_cast<size_t>(i)];
        c.id = i;
        std::string body = "{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"stream lane " +
                           std::to_string(i) + "\"}]}";
        c.req = "POST /v1/chat/completions HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
                "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\nConnection: close\r\n\r\n" + body;
        int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        set_nodelay(fd);
        c.fd = fd;
        c.t_start = Clock::now();
        int rc = connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        if (rc == 0) c.connected = true;
        else if (errno != EINPROGRESS) {
            close(fd);
            c.fd = -1;
            c.done = true;
            continue;
        }
        fd_to_idx[fd] = i;
        epoll_event ev{};
        ev.events = EPOLLOUT | EPOLLIN | EPOLLRDHUP;
        ev.data.fd = fd;
        epoll_ctl(ep, EPOLL_CTL_ADD, fd, &ev);
    }

    int finished = 0;
    for (auto& c : clis) if (c.done) ++finished;

    epoll_event evs[256];
    auto deadline = Clock::now() + std::chrono::seconds(60);
    while (finished < streams && Clock::now() < deadline) {
        int n = epoll_wait(ep, evs, 256, 100);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < n; ++i) {
            int fd = evs[i].data.fd;
            uint32_t ev = evs[i].events;
            auto it = fd_to_idx.find(fd);
            if (it == fd_to_idx.end()) continue;
            Cli& c = clis[static_cast<size_t>(it->second)];
            if (c.done) continue;

            auto finish_cli = [&]() {
                epoll_ctl(ep, EPOLL_CTL_DEL, c.fd, nullptr);
                close(c.fd);
                fd_to_idx.erase(c.fd);
                c.fd = -1;
                c.done = true;
                c.m.ok = (c.m.chunks >= expected_chunks);
                ++finished;
            };

            if (!c.sent && (ev & EPOLLOUT)) {
                if (!c.connected) {
                    int so_err = 0;
                    socklen_t sl = sizeof(so_err);
                    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) < 0 || so_err != 0) {
                        finish_cli();
                        continue;
                    }
                    c.connected = true;
                }
                while (c.req_off < c.req.size()) {
                    ssize_t w = send(fd, c.req.data() + c.req_off, c.req.size() - c.req_off, MSG_NOSIGNAL | MSG_DONTWAIT);
                    if (w > 0) c.req_off += static_cast<size_t>(w);
                    else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                    else { finish_cli(); break; }
                }
                if (c.done) continue;
                if (c.req_off >= c.req.size()) {
                    c.sent = true;
                    c.t_start = Clock::now();
                    epoll_event nev{};
                    nev.events = EPOLLIN | EPOLLRDHUP;
                    nev.data.fd = fd;
                    epoll_ctl(ep, EPOLL_CTL_MOD, fd, &nev);
                }
            }

            if (ev & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR)) {
                char buf[16384];
                bool eof = false;
                while (true) {
                    ssize_t r = recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
                    if (r > 0) {
                        auto now = Clock::now();
                        c.in.append(buf, static_cast<size_t>(r));
                        if (!c.hdr_done) {
                            size_t he = c.in.find("\r\n\r\n");
                            if (he != std::string::npos) {
                                c.hdr_done = true;
                                c.scan_pos = he + 4;
                            }
                        }
                        if (c.hdr_done) {
                            while (true) {
                                size_t dp = c.in.find("data: ", c.scan_pos);
                                if (dp == std::string::npos) break;
                                size_t nl = c.in.find('\n', dp);
                                if (nl == std::string::npos) break;
                                std::string_view line(c.in.data() + dp, nl - dp);
                                c.scan_pos = nl + 1;
                                if (line.find("[DONE]") != std::string_view::npos) {
                                    eof = true;
                                    break;
                                }
                                if (!c.got_first) {
                                    c.got_first = true;
                                    c.m.ttfb_ms = std::chrono::duration<double, std::milli>(now - c.t_start).count();
                                    c.last_evt = now;
                                } else {
                                    double gap = std::chrono::duration<double, std::milli>(now - c.last_evt).count();
                                    c.m.gaps_ms.push_back(gap);
                                    c.last_evt = now;
                                }
                                c.m.chunks += 1;
                            }
                        }
                    } else if (r == 0) {
                        eof = true;
                        break;
                    } else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        eof = true;
                        break;
                    }
                }
                if (eof) finish_cli();
            }
        }
    }

    double wall_s = std::chrono::duration<double>(Clock::now() - wall_t0).count();
    ProcSample ps1 = sample_proc(router_pid);
    close(ep);

    int ok_cnt = 0;
    int64_t total_chunks = 0;
    std::vector<double> ttfbs;
    std::vector<double> jitters;
    std::vector<double> gaps;
    ttfbs.reserve(static_cast<size_t>(streams));
    for (auto& c : clis) {
        if (c.fd >= 0) close(c.fd);
        if (c.m.ok) ++ok_cnt;
        total_chunks += c.m.chunks;
        if (c.got_first) ttfbs.push_back(c.m.ttfb_ms);
        for (double g : c.m.gaps_ms) {
            gaps.push_back(g);
            jitters.push_back(std::abs(g - target_interval_ms));
        }
    }

    double cpu_pct = (ps0.ok && ps1.ok && wall_s > 0.0) ? ((ps1.cpu_s - ps0.cpu_s) / wall_s * 100.0) : -1.0;
    double cpu_s = (ps0.ok && ps1.ok) ? (ps1.cpu_s - ps0.cpu_s) : -1.0;
    double rss_mib = ps1.ok ? ps1.rss_mib : -1.0;
    double agg_tok_s = (wall_s > 0.0) ? (static_cast<double>(total_chunks) / wall_s) : 0.0;

    std::printf(
        "{\"label\":\"%s\",\"streams\":%d,\"ok\":%d,\"total_chunks\":%lld,\"wall_s\":%.4f,"
        "\"agg_tok_s\":%.1f,\"router_cpu_pct\":%.1f,\"router_cpu_s\":%.3f,\"router_rss_mib\":%.1f,"
        "\"ttfb_p50_ms\":%.3f,\"ttfb_p95_ms\":%.3f,\"ttfb_p99_ms\":%.3f,"
        "\"gap_p50_ms\":%.3f,\"gap_p95_ms\":%.3f,\"gap_p99_ms\":%.3f,"
        "\"jitter_p50_ms\":%.3f,\"jitter_p95_ms\":%.3f,\"jitter_p99_ms\":%.3f}\n",
        label.c_str(), streams, ok_cnt, static_cast<long long>(total_chunks), wall_s,
        agg_tok_s, cpu_pct, cpu_s, rss_mib,
        percentile(ttfbs, 50), percentile(ttfbs, 95), percentile(ttfbs, 99),
        percentile(gaps, 50), percentile(gaps, 95), percentile(gaps, 99),
        percentile(jitters, 50), percentile(jitters, 95), percentile(jitters, 99));
    return (ok_cnt == streams) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    std::string mode = "bench";
    std::string ports_csv = "19001,19002,19003,19004";
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    int streams = 256;
    int chunks = 64;
    int interval_ms = 5;
    pid_t router_pid = 0;
    std::string label = "router";

    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = val();
        else if (a == "--ports") ports_csv = val();
        else if (a == "--host") host = val();
        else if (a == "--port") port = static_cast<uint16_t>(std::stoi(val()));
        else if (a == "--streams") streams = std::stoi(val());
        else if (a == "--chunks") chunks = std::stoi(val());
        else if (a == "--interval-ms") interval_ms = std::stoi(val());
        else if (a == "--router-pid") router_pid = static_cast<pid_t>(std::stol(val()));
        else if (a == "--label") label = val();
    }

    if (mode == "mock") {
        std::vector<std::thread> ths;
        std::istringstream ss(ports_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                uint16_t p = static_cast<uint16_t>(std::stoi(item));
                ths.emplace_back(run_mock_port, p, chunks, interval_ms);
            }
        }
        std::cout << "mock_sse_ready ports=" << ports_csv << " chunks=" << chunks << " interval_ms=" << interval_ms << std::endl;
        for (auto& t : ths) t.join();
        return 0;
    }

    return run_client_bench(host, port, streams, chunks, static_cast<double>(interval_ms), router_pid, label);
}
