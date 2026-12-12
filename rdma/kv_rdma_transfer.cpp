// kv_rdma_transfer.cpp — 400G ConnectX-7 libibverbs RC RDMA KV-Cache Peer-to-Peer Transfer & Benchmark.
//
// Zero external dependencies beyond POSIX + libibverbs (-libverbs -pthread).
// Build: g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread -o kv_rdma_transfer kv_rdma_transfer.cpp -libverbs
//
// Features:
//   - Auto-detects active RoCEv2 ConnectX-7 HCAs (PORT_ACTIVE + Ethernet) and their IPv4 RoCEv2 GID index.
//   - Automatically pairs local <-> remote HCAs on matching L2/L3 subnets for effortless dual-port 400G
//     (2x200G) striped transfers (or explicit --devs list).
//   - Multi-QP striped pipelined IBV_WR_RDMA_WRITE engine saturating dual 200G ConnectX-7 line rate.
//   - Uses bounded page-aligned pinned slab buffers (--slab-mib per link) so multi-tens-of-GiB KV caches
//     (32K..512K+ FP16 KV) transfer safely even when a peer node holds a live resident model in RAM.
//   - Deterministic SplitMix64 KV-like payload generation with per-run nonce + 64-bit XXH-style checksum
//     verification (receiver buffers poisoned with 0xA5 before transfer to guarantee bit-exact proof).

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <infiniband/verbs.h>
#include <iostream>
#include <memory>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

bool send_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
        if (n > 0) off += static_cast<size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

bool recv_all(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = recv(fd, p + off, len - off, 0);
        if (n > 0) off += static_cast<size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

// Fast 64-bit SplitMix64 payload fill (deterministic per link + run nonce)
inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void fill_kv_pattern(uint8_t* buf, size_t bytes, uint64_t seed) {
    auto* p = reinterpret_cast<uint64_t*>(buf);
    const size_t n64 = bytes / 8;
    // Parallelize across up to 8 threads for fast >100 GB/s buffer initialization
    unsigned nt = std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 8u);
    if (n64 < (1ULL << 20)) nt = 1;
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        size_t lo = (n64 * t) / nt;
        size_t hi = (n64 * (t + 1)) / nt;
        ths.emplace_back([p, lo, hi, seed, t]() {
            uint64_t st = seed ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL);
            for (size_t i = lo; i < hi; ++i) {
                p[i] = splitmix64(st);
            }
        });
    }
    for (auto& th : ths) th.join();
    for (size_t i = n64 * 8; i < bytes; ++i) {
        buf[i] = static_cast<uint8_t>((seed + i) & 0xFFu);
    }
}

// Fast parallel order-sensitive 64-bit block checksum (XXH64-style 4-lane accumulator per thread)
uint64_t checksum64_range(const uint8_t* buf, size_t bytes) {
    static constexpr uint64_t kP1 = 11400714785074694791ULL;
    static constexpr uint64_t kP2 = 14029467366897019727ULL;
    static constexpr uint64_t kP3 = 1609587929392839161ULL;

    auto rotl64 = [](uint64_t x, unsigned r) -> uint64_t {
        return (x << r) | (x >> (64u - r));
    };

    const auto* p = reinterpret_cast<const uint64_t*>(buf);
    const size_t n64 = bytes / 8;
    const unsigned nt = (n64 >= (1ULL << 20)) ? 8u : 1u;
    std::vector<uint64_t> partials(nt, 0);
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        size_t lo = (n64 * t) / nt;
        size_t hi = (n64 * (t + 1)) / nt;
        ths.emplace_back([&, t, lo, hi]() {
            uint64_t v1 = kP1 + kP2 + static_cast<uint64_t>(t) * kP3;
            uint64_t v2 = kP2 + static_cast<uint64_t>(lo);
            uint64_t v3 = kP3;
            uint64_t v4 = 0ULL - kP1;
            size_t i = lo;
            for (; i + 4 <= hi; i += 4) {
                v1 = rotl64(v1 + p[i + 0] * kP2, 31) * kP1;
                v2 = rotl64(v2 + p[i + 1] * kP2, 31) * kP1;
                v3 = rotl64(v3 + p[i + 2] * kP2, 31) * kP1;
                v4 = rotl64(v4 + p[i + 3] * kP2, 31) * kP1;
            }
            uint64_t acc = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
            for (; i < hi; ++i) {
                acc ^= rotl64(p[i] * kP2, 31) * kP1;
                acc = rotl64(acc, 27) * kP1 + kP3;
            }
            partials[t] = acc;
        });
    }
    for (auto& th : ths) th.join();

    uint64_t h = static_cast<uint64_t>(bytes) * kP1;
    for (unsigned t = 0; t < nt; ++t) {
        h ^= rotl64(partials[t] * kP2, 31) * kP1;
        h = rotl64(h, 27) * kP1 + kP3;
    }
    for (size_t i = n64 * 8; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(buf[i]) * kP3;
        h = rotl64(h, 11) * kP1;
    }
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

// ============================================================================
// ConnectX-7 RoCEv2 HCA Discovery & GID Index Selection
// ============================================================================
struct DiscoveredHca {
    std::string dev_name;
    uint8_t port_num = 1;
    int gid_index = -1;
    ibv_gid gid{};
    uint32_t ipv4_be = 0;
    uint32_t subnet24 = 0;
    ibv_mtu active_mtu = IBV_MTU_4096;
};

std::string read_sysfs_line(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::string s;
    std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

int find_rocev2_ipv4_gid(ibv_context* ctx, const std::string& dev_name, uint8_t port_num,
                         int gid_table_len, int forced_gid, ibv_gid& out_gid, uint32_t& out_ipv4_be) {
    auto is_ipv4_mapped = [](const ibv_gid& g, uint32_t& ip_be) -> bool {
        for (int i = 0; i < 10; ++i) {
            if (g.raw[i] != 0) return false;
        }
        if (g.raw[10] != 0xff || g.raw[11] != 0xff) return false;
        std::memcpy(&ip_be, &g.raw[12], 4);
        return ip_be != 0;
    };

    if (forced_gid >= 0) {
        if (ibv_query_gid(ctx, port_num, forced_gid, &out_gid) != 0) return -1;
        out_ipv4_be = 0;
        is_ipv4_mapped(out_gid, out_ipv4_be);
        return forced_gid;
    }

    int fallback_v2 = -1;
    ibv_gid fallback_gid{};
    for (int idx = 0; idx < std::min(gid_table_len, 64); ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, port_num, idx, &g) != 0) continue;
        bool all_zero = true;
        for (int b = 0; b < 16; ++b) if (g.raw[b] != 0) { all_zero = false; break; }
        if (all_zero) continue;

        std::string gtype = read_sysfs_line("/sys/class/infiniband/" + dev_name + "/ports/" +
                                            std::to_string(port_num) + "/gid_attrs/types/" + std::to_string(idx));
        bool is_v2 = (gtype.find("v2") != std::string::npos || gtype.find("V2") != std::string::npos);
        uint32_t ip_be = 0;
        if (is_v2 && is_ipv4_mapped(g, ip_be)) {
            out_gid = g;
            out_ipv4_be = ip_be;
            return idx;
        }
        if (is_v2 && fallback_v2 < 0) {
            fallback_v2 = idx;
            fallback_gid = g;
        }
    }
    if (fallback_v2 >= 0) {
        out_gid = fallback_gid;
        out_ipv4_be = 0;
        return fallback_v2;
    }
    return -1;
}

std::vector<DiscoveredHca> discover_hcas(const std::vector<std::string>& requested_devs, int forced_gid) {
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    std::vector<DiscoveredHca> out;
    if (!dev_list || num_devs <= 0) return out;

    auto wanted = [&](const std::string& name) -> bool {
        if (requested_devs.empty()) return true;
        return std::find(requested_devs.begin(), requested_devs.end(), name) != requested_devs.end();
    };

    for (int i = 0; i < num_devs; ++i) {
        std::string dname = ibv_get_device_name(dev_list[i]);
        if (!wanted(dname)) continue;
        ibv_context* ctx = ibv_open_device(dev_list[i]);
        if (!ctx) continue;
        ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) == 0 &&
            pattr.state == IBV_PORT_ACTIVE &&
            pattr.link_layer == IBV_LINK_LAYER_ETHERNET) {
            ibv_gid gid{};
            uint32_t ip_be = 0;
            int gidx = find_rocev2_ipv4_gid(ctx, dname, 1, pattr.gid_tbl_len, forced_gid, gid, ip_be);
            if (gidx >= 0) {
                DiscoveredHca h;
                h.dev_name = dname;
                h.port_num = 1;
                h.gid_index = gidx;
                h.gid = gid;
                h.ipv4_be = ip_be;
                h.subnet24 = ntohl(ip_be) & 0xFFFFFF00u;
                h.active_mtu = pattr.active_mtu;
                out.push_back(std::move(h));
            }
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(dev_list);

    // Preserve user-specified ordering when --devs was explicitly provided
    if (!requested_devs.empty()) {
        std::vector<DiscoveredHca> ordered;
        for (const auto& name : requested_devs) {
            for (const auto& h : out) {
                if (h.dev_name == name) ordered.push_back(h);
            }
        }
        return ordered;
    }
    return out;
}

// ============================================================================
// Wire Control-Plane Messages (TCP OOB Handshake)
// ============================================================================
struct WireHcaInfo {
    char dev_name[32];
    uint32_t subnet24;
    uint32_t ipv4_be;
    uint32_t active_mtu;
    uint32_t gid_index;
    uint8_t gid[16];
};

struct WireRunParams {
    uint64_t total_bytes;
    uint64_t slab_bytes;
    uint64_t chunk_bytes;
    uint64_t run_nonce;
    uint32_t num_links;
    uint32_t qps_per_link;
    uint32_t max_inflight_wrs;
    uint32_t verify_checksum;
};

struct WireQpInfo {
    uint32_t link_idx;
    uint32_t qp_idx;
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t mtu;
    uint64_t remote_addr;
    uint8_t gid[16];
};

struct WireDoneMsg {
    uint64_t expected_crc64;
    uint64_t verified_bytes_per_link;
};

struct WireVerifyReply {
    uint64_t actual_crc64;
    uint64_t server_verify_us;
};

// ============================================================================
// Active RDMA Link Context (1 HCA + N RC QPs + 1 Pinned Slab MR)
// ============================================================================
struct RdmaLink {
    DiscoveredHca info;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_mr* mr = nullptr;
    uint8_t* buf = nullptr;
    size_t slab_bytes = 0;
    std::vector<ibv_cq*> cqs;
    std::vector<ibv_qp*> qps;
    std::vector<uint32_t> psns;
    uint32_t remote_rkey = 0;
    uint64_t remote_addr = 0;

    ~RdmaLink() {
        for (auto* qp : qps) if (qp) ibv_destroy_qp(qp);
        for (auto* cq : cqs) if (cq) ibv_destroy_cq(cq);
        if (mr) ibv_dereg_mr(mr);
        if (buf) std::free(buf);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }

    bool init(const DiscoveredHca& h, size_t slab_sz, uint32_t n_qps, uint32_t max_wrs, bool poison_recv) {
        info = h;
        slab_bytes = slab_sz;
        int num_devs = 0;
        ibv_device** list = ibv_get_device_list(&num_devs);
        if (!list) return false;
        ibv_device* target = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            if (h.dev_name == ibv_get_device_name(list[i])) {
                target = list[i];
                break;
            }
        }
        if (target) ctx = ibv_open_device(target);
        ibv_free_device_list(list);
        if (!ctx) return false;

        pd = ibv_alloc_pd(ctx);
        if (!pd) return false;

        // 2 MiB page alignment for optimal ConnectX-7 DMA / PCIe TLP alignment
        if (posix_memalign(reinterpret_cast<void**>(&buf), 2 * 1024 * 1024, slab_bytes) != 0 || !buf) {
            return false;
        }
        if (poison_recv) {
            std::memset(buf, 0xA5, slab_bytes);
        }

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        mr = ibv_reg_mr(pd, buf, slab_bytes, access);
        if (!mr) {
            std::cerr << "ibv_reg_mr failed on " << h.dev_name << " (" << slab_bytes << " B): "
                      << std::strerror(errno) << "\n";
            return false;
        }

        ibv_device_attr dev_attr{};
        ibv_query_device(ctx, &dev_attr);

        cqs.resize(n_qps, nullptr);
        qps.resize(n_qps, nullptr);
        psns.resize(n_qps, 0);

        for (uint32_t q = 0; q < n_qps; ++q) {
            cqs[q] = ibv_create_cq(ctx, static_cast<int>(max_wrs * 4 + 32), nullptr, nullptr, 0);
            if (!cqs[q]) return false;

            ibv_qp_init_attr qinit{};
            qinit.send_cq = cqs[q];
            qinit.recv_cq = cqs[q];
            qinit.qp_type = IBV_QPT_RC;
            qinit.sq_sig_all = 0;
            qinit.cap.max_send_wr = std::min<uint32_t>(max_wrs * 2 + 16, static_cast<uint32_t>(dev_attr.max_qp_wr));
            qinit.cap.max_recv_wr = 16;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;

            qps[q] = ibv_create_qp(pd, &qinit);
            if (!qps[q]) return false;

            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = h.port_num;
            attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
            if (ibv_modify_qp(qps[q], &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                std::cerr << "ibv_modify_qp(INIT) failed on " << h.dev_name << ": " << std::strerror(errno) << "\n";
                return false;
            }
            psns[q] = static_cast<uint32_t>((0x123400u + q * 17u) & 0xFFFFFFu);
        }
        return true;
    }

    bool connect_qp(uint32_t q, const WireQpInfo& rem) {
        ibv_device_attr dev_attr{};
        ibv_query_device(ctx, &dev_attr);
        uint8_t rd_atom = static_cast<uint8_t>(std::min<int>(16, std::max<int>(1, dev_attr.max_qp_rd_atom)));

        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = static_cast<ibv_mtu>(std::min<uint32_t>(static_cast<uint32_t>(info.active_mtu), rem.mtu));
        rtr.dest_qp_num = rem.qpn;
        rtr.rq_psn = rem.psn;
        rtr.max_dest_rd_atomic = rd_atom;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.port_num = info.port_num;
        rtr.ah_attr.sl = 0;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(info.gid_index);
        rtr.ah_attr.grh.traffic_class = 0;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, rem.gid, 16);

        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                       IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qps[q], &rtr, rtr_mask) != 0) {
            std::cerr << "ibv_modify_qp(RTR) failed on " << info.dev_name << ": " << std::strerror(errno) << "\n";
            return false;
        }

        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.timeout = 14;
        rts.retry_cnt = 7;
        rts.rnr_retry = 7;
        rts.sq_psn = psns[q];
        rts.max_rd_atomic = rd_atom;

        int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                       IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        if (ibv_modify_qp(qps[q], &rts, rts_mask) != 0) {
            std::cerr << "ibv_modify_qp(RTS) failed on " << info.dev_name << ": " << std::strerror(errno) << "\n";
            return false;
        }
        remote_rkey = rem.rkey;
        remote_addr = rem.remote_addr;
        return true;
    }
};

// ============================================================================
// Server Mode (Receiver / Decode Node in 1P+3D)
// ============================================================================
int run_server(uint16_t listen_port, const std::vector<std::string>& req_devs, int forced_gid, bool once) {
    auto local_hcas = discover_hcas(req_devs, forced_gid);
    if (local_hcas.empty()) {
        std::cerr << "No active RoCEv2 ConnectX-7 HCAs found.\n";
        return 1;
    }
    std::cerr << "[server] discovered " << local_hcas.size() << " active RoCEv2 HCA(s):";
    for (const auto& h : local_hcas) {
        std::cerr << " " << h.dev_name << "(gid=" << h.gid_index << ")";
    }
    std::cerr << std::endl;

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(listen_port);
    if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(lfd, 16) != 0) {
        std::cerr << "[server] bind/listen failed on port " << listen_port << ": " << std::strerror(errno) << "\n";
        close(lfd);
        return 1;
    }
    std::cerr << "[server] listening on TCP control port " << listen_port << std::endl;

    do {
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nd = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));

        // 1) Send local HCA inventory so client can auto-match subnets
        uint32_t n_hcas = static_cast<uint32_t>(local_hcas.size());
        std::vector<WireHcaInfo> wire_hcas(n_hcas);
        for (uint32_t i = 0; i < n_hcas; ++i) {
            std::memset(&wire_hcas[i], 0, sizeof(WireHcaInfo));
            std::snprintf(wire_hcas[i].dev_name, sizeof(wire_hcas[i].dev_name), "%s", local_hcas[i].dev_name.c_str());
            wire_hcas[i].subnet24 = local_hcas[i].subnet24;
            wire_hcas[i].ipv4_be = local_hcas[i].ipv4_be;
            wire_hcas[i].active_mtu = static_cast<uint32_t>(local_hcas[i].active_mtu);
            wire_hcas[i].gid_index = static_cast<uint32_t>(local_hcas[i].gid_index);
            std::memcpy(wire_hcas[i].gid, local_hcas[i].gid.raw, 16);
        }
        if (!send_all(cfd, &n_hcas, sizeof(n_hcas)) ||
            !send_all(cfd, wire_hcas.data(), wire_hcas.size() * sizeof(WireHcaInfo))) {
            close(cfd);
            continue;
        }

        // 2) Receive selected server HCA indices + run parameters
        WireRunParams params{};
        if (!recv_all(cfd, &params, sizeof(params)) || params.num_links == 0 || params.num_links > 16) {
            close(cfd);
            continue;
        }
        std::vector<uint32_t> selected_hca_idx(params.num_links);
        if (!recv_all(cfd, selected_hca_idx.data(), params.num_links * sizeof(uint32_t))) {
            close(cfd);
            continue;
        }

        // 3) Allocate pinned slab MRs (poisoned with 0xA5) & QPs on each selected HCA
        std::vector<std::unique_ptr<RdmaLink>> links;
        bool init_ok = true;
        for (uint32_t l = 0; l < params.num_links; ++l) {
            if (selected_hca_idx[l] >= local_hcas.size()) { init_ok = false; break; }
            auto lk = std::make_unique<RdmaLink>();
            if (!lk->init(local_hcas[selected_hca_idx[l]], params.slab_bytes, params.qps_per_link,
                          params.max_inflight_wrs, params.verify_checksum != 0)) {
                init_ok = false;
                break;
            }
            links.push_back(std::move(lk));
        }

        uint32_t status_ok = init_ok ? 1u : 0u;
        send_all(cfd, &status_ok, sizeof(status_ok));
        if (!init_ok) {
            close(cfd);
            continue;
        }

        // 4) Exchange QP connection tuples
        const size_t total_qps = static_cast<size_t>(params.num_links) * params.qps_per_link;
        std::vector<WireQpInfo> srv_qps(total_qps);
        std::vector<WireQpInfo> cli_qps(total_qps);
        for (uint32_t l = 0; l < params.num_links; ++l) {
            for (uint32_t q = 0; q < params.qps_per_link; ++q) {
                auto& w = srv_qps[static_cast<size_t>(l) * params.qps_per_link + q];
                w.link_idx = l;
                w.qp_idx = q;
                w.qpn = links[l]->qps[q]->qp_num;
                w.psn = links[l]->psns[q];
                w.rkey = links[l]->mr->rkey;
                w.mtu = static_cast<uint32_t>(links[l]->info.active_mtu);
                w.remote_addr = reinterpret_cast<uint64_t>(links[l]->buf);
                std::memcpy(w.gid, links[l]->info.gid.raw, 16);
            }
        }
        if (!send_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo)) ||
            !recv_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) {
            close(cfd);
            continue;
        }

        bool conn_ok = true;
        for (size_t i = 0; i < total_qps; ++i) {
            if (!links[cli_qps[i].link_idx]->connect_qp(cli_qps[i].qp_idx, cli_qps[i])) {
                conn_ok = false;
                break;
            }
        }
        uint32_t ready = conn_ok ? 1u : 0u;
        send_all(cfd, &ready, sizeof(ready));
        if (!conn_ok) {
            close(cfd);
            continue;
        }

        // 5) Wait for RDMA transfer completion notification & verify bit-exact checksum
        WireDoneMsg done{};
        if (recv_all(cfd, &done, sizeof(done))) {
            WireVerifyReply rep{};
            if (params.verify_checksum && done.verified_bytes_per_link > 0) {
                auto vt0 = Clock::now();
                uint64_t combined = 0x517cc1b727220a95ULL;
                for (uint32_t l = 0; l < params.num_links; ++l) {
                    size_t vbytes = std::min<size_t>(done.verified_bytes_per_link, links[l]->slab_bytes);
                    uint64_t lc = checksum64_range(links[l]->buf, vbytes);
                    combined ^= lc + 0x9e3779b97f4a7c15ULL + (combined << 6) + (combined >> 2);
                }
                rep.actual_crc64 = combined;
                rep.server_verify_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - vt0).count());
            }
            send_all(cfd, &rep, sizeof(rep));
        }
        close(cfd);
    } while (!once);

    close(lfd);
    return 0;
}

// ============================================================================
// Client Mode (Sender / Prefill Node in 1P+3D)
// ============================================================================
int connect_tcp(const std::string& host, uint16_t port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    std::string ps = std::to_string(port);
    if (getaddrinfo(host.c_str(), ps.c_str(), &hints, &res) != 0 || !res) return -1;
    int fd = -1;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd >= 0) {
        int nd = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    }
    return fd;
}

int run_client(const std::string& peer, uint16_t port, const std::vector<std::string>& req_devs,
               int forced_gid, uint64_t total_mib, uint64_t slab_mib, uint64_t chunk_mib,
               uint32_t qps_per_link, uint32_t max_inflight, int max_links, bool verify,
               const std::string& label) {
    auto local_hcas = discover_hcas(req_devs, forced_gid);
    if (local_hcas.empty()) {
        std::cerr << "[client] No active RoCEv2 ConnectX-7 HCAs found.\n";
        return 1;
    }

    int cfd = connect_tcp(peer, port);
    if (cfd < 0) {
        std::cerr << "[client] TCP control connect failed to " << peer << ":" << port << "\n";
        return 1;
    }

    // 1) Receive server HCA inventory and auto-pair matching IPv4 /24 subnets
    uint32_t n_srv = 0;
    if (!recv_all(cfd, &n_srv, sizeof(n_srv)) || n_srv == 0 || n_srv > 32) {
        std::cerr << "[client] Failed to read server HCA inventory\n";
        close(cfd);
        return 1;
    }
    std::vector<WireHcaInfo> srv_hcas(n_srv);
    if (!recv_all(cfd, srv_hcas.data(), n_srv * sizeof(WireHcaInfo))) {
        close(cfd);
        return 1;
    }

    struct Pair {
        DiscoveredHca local;
        uint32_t srv_idx;
        std::string srv_name;
    };
    std::vector<Pair> pairs;
    std::vector<bool> srv_used(n_srv, false);
    for (const auto& lh : local_hcas) {
        if (lh.subnet24 == 0) continue;
        for (uint32_t si = 0; si < n_srv; ++si) {
            if (!srv_used[si] && srv_hcas[si].subnet24 == lh.subnet24) {
                pairs.push_back({lh, si, srv_hcas[si].dev_name});
                srv_used[si] = true;
                break;
            }
        }
    }
    // Fallback positional pairing if no IPv4 subnet match (e.g., IPv6 link-local GID)
    if (pairs.empty()) {
        size_t m = std::min<size_t>(local_hcas.size(), n_srv);
        for (size_t i = 0; i < m; ++i) {
            pairs.push_back({local_hcas[i], static_cast<uint32_t>(i), srv_hcas[i].dev_name});
        }
    }
    if (max_links > 0 && pairs.size() > static_cast<size_t>(max_links)) {
        pairs.resize(static_cast<size_t>(max_links));
    }
    if (pairs.empty()) {
        std::cerr << "[client] No matching RoCEv2 HCA pairs found between peers.\n";
        close(cfd);
        return 1;
    }

    const uint32_t num_links = static_cast<uint32_t>(pairs.size());
    const uint64_t total_bytes = total_mib * 1024ULL * 1024ULL;
    const uint64_t chunk_bytes = chunk_mib * 1024ULL * 1024ULL;
    const uint64_t bytes_per_link = ((total_bytes / num_links) + chunk_bytes - 1) / chunk_bytes * chunk_bytes;
    const uint64_t actual_total_bytes = bytes_per_link * num_links;
    uint64_t slab_bytes = std::min<uint64_t>(slab_mib * 1024ULL * 1024ULL, bytes_per_link);
    slab_bytes = ((slab_bytes + chunk_bytes - 1) / chunk_bytes) * chunk_bytes;

    WireRunParams params{};
    params.total_bytes = actual_total_bytes;
    params.slab_bytes = slab_bytes;
    params.chunk_bytes = chunk_bytes;
    params.run_nonce = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    params.num_links = num_links;
    params.qps_per_link = qps_per_link;
    params.max_inflight_wrs = max_inflight;
    params.verify_checksum = verify ? 1u : 0u;

    std::vector<uint32_t> srv_indices(num_links);
    for (uint32_t l = 0; l < num_links; ++l) srv_indices[l] = pairs[l].srv_idx;

    if (!send_all(cfd, &params, sizeof(params)) ||
        !send_all(cfd, srv_indices.data(), num_links * sizeof(uint32_t))) {
        close(cfd);
        return 1;
    }

    uint32_t srv_ok = 0;
    if (!recv_all(cfd, &srv_ok, sizeof(srv_ok)) || srv_ok != 1) {
        std::cerr << "[client] Server failed to initialize RDMA MRs/QPs\n";
        close(cfd);
        return 1;
    }

    // 2) Allocate local source KV slab MRs, fill deterministic nonced KV pattern, compute expected checksum
    std::vector<std::unique_ptr<RdmaLink>> links;
    for (uint32_t l = 0; l < num_links; ++l) {
        auto lk = std::make_unique<RdmaLink>();
        if (!lk->init(pairs[l].local, slab_bytes, qps_per_link, max_inflight, false)) {
            std::cerr << "[client] Failed to init local RDMA link " << pairs[l].local.dev_name << "\n";
            close(cfd);
            return 1;
        }
        fill_kv_pattern(lk->buf, slab_bytes, params.run_nonce ^ (static_cast<uint64_t>(l + 1) * 0xA0761D6478BD642FULL));
        links.push_back(std::move(lk));
    }

    uint64_t expected_crc64 = 0;
    if (verify) {
        uint64_t combined = 0x517cc1b727220a95ULL;
        for (uint32_t l = 0; l < num_links; ++l) {
            uint64_t lc = checksum64_range(links[l]->buf, slab_bytes);
            combined ^= lc + 0x9e3779b97f4a7c15ULL + (combined << 6) + (combined >> 2);
        }
        expected_crc64 = combined;
    }

    // 3) Exchange QP connection tuples & transition to RTS
    const size_t total_qps = static_cast<size_t>(num_links) * qps_per_link;
    std::vector<WireQpInfo> srv_qps(total_qps);
    std::vector<WireQpInfo> cli_qps(total_qps);
    if (!recv_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo))) {
        close(cfd);
        return 1;
    }
    for (uint32_t l = 0; l < num_links; ++l) {
        for (uint32_t q = 0; q < qps_per_link; ++q) {
            auto& w = cli_qps[static_cast<size_t>(l) * qps_per_link + q];
            w.link_idx = l;
            w.qp_idx = q;
            w.qpn = links[l]->qps[q]->qp_num;
            w.psn = links[l]->psns[q];
            w.rkey = links[l]->mr->rkey;
            w.mtu = static_cast<uint32_t>(links[l]->info.active_mtu);
            w.remote_addr = reinterpret_cast<uint64_t>(links[l]->buf);
            std::memcpy(w.gid, links[l]->info.gid.raw, 16);
        }
    }
    if (!send_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) {
        close(cfd);
        return 1;
    }
    for (size_t i = 0; i < total_qps; ++i) {
        if (!links[srv_qps[i].link_idx]->connect_qp(srv_qps[i].qp_idx, srv_qps[i])) {
            std::cerr << "[client] QP connect failed\n";
            close(cfd);
            return 1;
        }
    }
    uint32_t srv_ready = 0;
    if (!recv_all(cfd, &srv_ready, sizeof(srv_ready)) || srv_ready != 1) {
        std::cerr << "[client] Server not ready\n";
        close(cfd);
        return 1;
    }

    // 4) Execute Multi-HCA Multi-QP Striped IBV_WR_RDMA_WRITE Transfer!
    std::atomic<bool> transfer_err{false};
    std::atomic<uint32_t> ready_threads{0};
    std::atomic<bool> go{false};

    const uint64_t chunks_per_link = bytes_per_link / chunk_bytes;
    const uint64_t slab_chunks = slab_bytes / chunk_bytes;

    std::vector<std::thread> workers;
    workers.reserve(num_links);

    for (uint32_t l = 0; l < num_links; ++l) {
        workers.emplace_back([&, l]() {
            RdmaLink& lk = *links[l];
            std::vector<uint32_t> inflight(qps_per_link, 0);
            std::vector<uint64_t> qp_posted(qps_per_link, 0);
            std::vector<uint64_t> qp_completed(qps_per_link, 0);

            ready_threads.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}

            uint64_t next_chunk = 0;
            uint64_t total_completed = 0;
            ibv_wc wcs[32];

            while (total_completed < chunks_per_link && !transfer_err.load(std::memory_order_relaxed)) {
                // Post pipelined RDMA writes across all QPs on this HCA
                for (uint32_t q = 0; q < qps_per_link && next_chunk < chunks_per_link; ++q) {
                    while (inflight[q] < max_inflight && next_chunk < chunks_per_link) {
                        uint64_t slot = next_chunk % slab_chunks;
                        uint64_t off = slot * chunk_bytes;

                        ibv_sge sge{};
                        sge.addr = reinterpret_cast<uint64_t>(lk.buf + off);
                        sge.length = static_cast<uint32_t>(chunk_bytes);
                        sge.lkey = lk.mr->lkey;

                        ibv_send_wr wr{};
                        wr.wr_id = next_chunk;
                        wr.sg_list = &sge;
                        wr.num_sge = 1;
                        wr.opcode = IBV_WR_RDMA_WRITE;
                        wr.send_flags = IBV_SEND_SIGNALED;
                        wr.wr.rdma.remote_addr = lk.remote_addr + off;
                        wr.wr.rdma.rkey = lk.remote_rkey;

                        ibv_send_wr* bad = nullptr;
                        if (ibv_post_send(lk.qps[q], &wr, &bad) != 0) {
                            std::cerr << "[client] ibv_post_send failed on " << lk.info.dev_name
                                      << ": " << std::strerror(errno) << "\n";
                            transfer_err.store(true, std::memory_order_relaxed);
                            return;
                        }
                        ++inflight[q];
                        ++qp_posted[q];
                        ++next_chunk;
                    }
                }
                // Poll all CQs on this HCA
                for (uint32_t q = 0; q < qps_per_link; ++q) {
                    if (inflight[q] == 0) continue;
                    int n = ibv_poll_cq(lk.cqs[q], 32, wcs);
                    if (n < 0) {
                        transfer_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (int i = 0; i < n; ++i) {
                        if (wcs[i].status != IBV_WC_SUCCESS) {
                            std::cerr << "[client] WC error on " << lk.info.dev_name
                                      << " status=" << ibv_wc_status_str(wcs[i].status) << "\n";
                            transfer_err.store(true, std::memory_order_relaxed);
                            return;
                        }
                        --inflight[q];
                        ++qp_completed[q];
                        ++total_completed;
                    }
                }
            }
        });
    }

    while (ready_threads.load(std::memory_order_acquire) < num_links) {
        std::this_thread::yield();
    }
    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : workers) th.join();
    double elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();

    if (transfer_err.load()) {
        close(cfd);
        return 1;
    }

    // 5) Notify server & verify end-to-end bit-exact checksum
    WireDoneMsg done{};
    done.expected_crc64 = expected_crc64;
    done.verified_bytes_per_link = verify ? slab_bytes : 0ULL;
    WireVerifyReply rep{};
    bool verify_ok = false;
    if (send_all(cfd, &done, sizeof(done)) && recv_all(cfd, &rep, sizeof(rep))) {
        verify_ok = (!verify) || (rep.actual_crc64 == expected_crc64);
    }
    close(cfd);

    double gib = static_cast<double>(actual_total_bytes) / (1024.0 * 1024.0 * 1024.0);
    double gb = static_cast<double>(actual_total_bytes) / 1e9;
    double gbps_bytes = gb / elapsed_s;
    double gib_s = gib / elapsed_s;
    double gbit_s = (static_cast<double>(actual_total_bytes) * 8.0 / 1e9) / elapsed_s;
    double latency_ms = elapsed_s * 1000.0;

    std::string pair_desc;
    for (uint32_t l = 0; l < num_links; ++l) {
        if (l > 0) pair_desc += "+";
        pair_desc += pairs[l].local.dev_name + "->" + pairs[l].srv_name;
    }

    std::printf(
        "{\"label\":\"%s\",\"links\":%u,\"link_map\":\"%s\",\"qps_per_link\":%u,"
        "\"total_bytes\":%" PRIu64 ",\"total_gib\":%.3f,\"slab_total_gib\":%.3f,"
        "\"latency_ms\":%.2f,\"bw_gb_s\":%.2f,\"bw_gib_s\":%.2f,\"bw_gbit_s\":%.1f,"
        "\"expected_crc64\":\"%016" PRIx64 "\",\"actual_crc64\":\"%016" PRIx64 "\","
        "\"server_verify_ms\":%.2f,\"checksum\":\"%s\"}\n",
        label.c_str(), num_links, pair_desc.c_str(), qps_per_link,
        actual_total_bytes, gib, static_cast<double>(slab_bytes * num_links) / (1024.0 * 1024.0 * 1024.0),
        latency_ms, gbps_bytes, gib_s, gbit_s,
        expected_crc64, rep.actual_crc64,
        static_cast<double>(rep.server_verify_us) / 1000.0,
        verify_ok ? "PASS" : "FAIL");
    return verify_ok ? 0 : 1;
}

void print_usage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  Server (Decode Receiver): " << prog << " --mode server [--port 18515] [--devs auto|dev0,dev1] [--once]\n"
              << "  Client (Prefill Sender) : " << prog << " --mode client --peer <IP> [--port 18515] [--devs auto|dev0,dev1]\n"
              << "                            [--total-mib 2560] [--slab-mib 1024] [--chunk-mib 4]\n"
              << "                            [--qps-per-link 4] [--max-inflight 16] [--max-links 2]\n"
              << "                            [--gid-index -1] [--no-verify] [--label name]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    std::string mode = "server";
    std::string peer;
    uint16_t port = 18515;
    std::string devs_csv = "auto";
    int gid_index = -1;
    uint64_t total_mib = 2560;
    uint64_t slab_mib = 1024;
    uint64_t chunk_mib = 4;
    uint32_t qps_per_link = 4;
    uint32_t max_inflight = 16;
    int max_links = 2;
    bool verify = true;
    bool once = false;
    std::string label = "kv-transfer";

    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = val();
        else if (a == "--peer") peer = val();
        else if (a == "--port") port = static_cast<uint16_t>(std::stoi(val()));
        else if (a == "--devs") devs_csv = val();
        else if (a == "--gid-index") gid_index = std::stoi(val());
        else if (a == "--total-mib") total_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--slab-mib") slab_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--chunk-mib") chunk_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--qps-per-link") qps_per_link = static_cast<uint32_t>(std::stoul(val()));
        else if (a == "--max-inflight") max_inflight = static_cast<uint32_t>(std::stoul(val()));
        else if (a == "--max-links") max_links = std::stoi(val());
        else if (a == "--no-verify") verify = false;
        else if (a == "--once") once = true;
        else if (a == "--label") label = val();
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    std::vector<std::string> req_devs;
    if (devs_csv != "auto" && !devs_csv.empty()) {
        req_devs = split_csv(devs_csv);
    }

    if (mode == "server") {
        return run_server(port, req_devs, gid_index, once);
    }
    if (peer.empty()) {
        std::cerr << "--peer is required in client mode\n";
        print_usage(argv[0]);
        return 2;
    }
    return run_client(peer, port, req_devs, gid_index, total_mib, slab_mib, chunk_mib,
                      qps_per_link, max_inflight, max_links, verify, label);
}
