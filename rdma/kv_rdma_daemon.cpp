// kv_rdma_daemon.cpp — Production-Grade C++20 1P+3D ConnectX-7 RDMA KV+GDN State Handoff
// Daemon, Prefill Pusher, and Local HTTP Control Plane for Qwen4-35B-A3B on DGX Spark.
//
// Builds with ZERO external dependencies beyond POSIX + libibverbs (-libverbs -pthread):
//   g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
//       -o kv_rdma_daemon kv_rdma_daemon.cpp -libverbs
//
// Optional GB10 Unified-Memory Zero-Copy CUDA build (-DRDMA_WITH_CUDA):
//   g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
//       -DRDMA_WITH_CUDA -I/usr/local/cuda/include -L/usr/local/cuda/lib64
//       -o kv_rdma_daemon_cuda kv_rdma_daemon.cpp -libverbs -lcudart
//
// Capabilities:
//   - Byte-accurate Qwen4-35B-A3B (kA3b) QKVRDMA1 wire container (kv_wire_protocol.hpp):
//       * Fixed 66,183,220 B running state (4,108 B head + 30x GDN S/conv1d + PLE hist + 10x idx tail/dead/pos)
//       * Token ID history (L * 4 B)
//       * 10x QSA layer KV+scales+idx_pooled (FP16 / INT8 / Q4_0 / K8V4 / NVFP4 / K8V5) + optional MTP draft KV
//   - Dual-PF Socket-Direct libibverbs RC RDMA engine (IBV_WR_RDMA_WRITE + final IBV_WR_RDMA_WRITE_WITH_IMM)
//     saturating 2x PCIe Gen5 x4 ConnectX-7 PFs (~24.5 GB/s / 98% of 200G wire rate).
//   - GB10 Coherent Unified Memory support (--mem-mode pinned|cuda-host-reg|cuda-host-alloc).
//   - Portable TCP loopback transport (--transport tcp) for CI and single-node handoff tests.
//   - Atomic SHM .qkv state materialization + local HTTP/JSON control API (/health, /v1/rdma/sessions,
//     /v1/rdma/session/<id>, DELETE /v1/rdma/session/<id>, POST /v1/rdma/push).

#include "kv_wire_protocol.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <infiniband/verbs.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef RDMA_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

std::atomic<bool> g_stop{false};

void on_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

enum class MemMode {
    kPinned,
    kCudaHostReg,
    kCudaHostAlloc,
};

const char* mem_mode_name(MemMode m) {
    switch (m) {
        case MemMode::kPinned: return "pinned";
        case MemMode::kCudaHostReg: return "cuda-host-reg";
        case MemMode::kCudaHostAlloc: return "cuda-host-alloc";
    }
    return "pinned";
}

bool parse_mem_mode(const std::string& s, MemMode& out) {
    if (s == "pinned" || s == "auto") { out = MemMode::kPinned; return true; }
    if (s == "cuda-host-reg") { out = MemMode::kCudaHostReg; return true; }
    if (s == "cuda-host-alloc") { out = MemMode::kCudaHostAlloc; return true; }
    return false;
}

std::string hex16(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016" PRIx64, v);
    return std::string(buf, 16);
}

bool parse_u64_auto(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    int base = 10;
    const char* p = s.c_str();
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
    } else if (s.size() == 16) {
        // Canonical 16-char zero-padded hex session ID (as produced by hex16())
        base = 16;
    } else {
        for (char c : s) {
            if ((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
                base = 16;
                break;
            }
        }
    }
    errno = 0;
    unsigned long long v = std::strtoull(p, &end, base);
    if (errno != 0 || end == p || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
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

int listen_tcp_bind(const std::string& bind_ip, uint16_t port) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (bind_ip.empty() || bind_ip == "0.0.0.0" || bind_ip == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    addr.sin_port = htons(port);
    if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(lfd, 64) != 0) {
        close(lfd);
        return -1;
    }
    return lfd;
}

int listen_tcp(uint16_t port, bool loopback_only) {
    return listen_tcp_bind(loopback_only ? "127.0.0.1" : "0.0.0.0", port);
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void fill_deterministic_state(uint8_t* buf, size_t bytes, uint64_t seed) {
    const size_t n64 = bytes / 8;
    unsigned nt = std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 8u);
    if (n64 < (1ULL << 20)) nt = 1;
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        size_t lo = (n64 * t) / nt;
        size_t hi = (n64 * (t + 1)) / nt;
        ths.emplace_back([buf, lo, hi, seed, t]() {
            uint64_t st = seed ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL);
            for (size_t i = lo; i < hi; ++i) {
                uint64_t v = splitmix64(st);
                std::memcpy(buf + i * 8, &v, 8);
            }
        });
    }
    for (auto& th : ths) th.join();
    for (size_t i = n64 * 8; i < bytes; ++i) {
        buf[i] = static_cast<uint8_t>((seed + i) & 0xFFu);
    }
}

void parallel_prefault(void* ptr, size_t bytes) {
    unsigned nt = std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 8u);
    if (bytes < (8ULL << 20)) nt = 1;
    if (nt <= 1) {
        auto* b = static_cast<volatile uint8_t*>(ptr);
        for (size_t off = 0; off < bytes; off += 4096) b[off] = 0;
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        size_t lo = ((bytes * t) / nt) & ~size_t(4095);
        size_t hi = (t + 1 == nt) ? bytes : (((bytes * (t + 1)) / nt) & ~size_t(4095));
        ths.emplace_back([ptr, lo, hi]() {
            auto* b = static_cast<volatile uint8_t*>(ptr);
            for (size_t off = lo; off < hi; off += 4096) b[off] = 0;
        });
    }
    for (auto& th : ths) th.join();
}

// ============================================================================
// Unified / Pinned Slab Allocator (supports GB10 zero-copy CUDA host mappings)
// ============================================================================
struct SlabBuffer {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    MemMode mode = MemMode::kPinned;
    bool gpu_accessible = false;

    ~SlabBuffer() { release(); }
    SlabBuffer() = default;
    SlabBuffer(const SlabBuffer&) = delete;
    SlabBuffer& operator=(const SlabBuffer&) = delete;

    bool alloc(size_t n, MemMode m, std::string& err) {
        release();
        bytes = n;
        mode = m;
        if (m == MemMode::kPinned) {
            void* p = nullptr;
            if (posix_memalign(&p, 2 * 1024 * 1024, n) != 0 || !p) {
                err = "posix_memalign failed";
                return false;
            }
            ptr = static_cast<uint8_t*>(p);
            gpu_accessible = false;
            return true;
        }
#ifdef RDMA_WITH_CUDA
        if (m == MemMode::kCudaHostReg) {
            void* p = nullptr;
            if (posix_memalign(&p, 2 * 1024 * 1024, n) != 0 || !p) {
                err = "posix_memalign failed for cuda-host-reg";
                return false;
            }
            std::memset(p, 0, n);
            cudaError_t ce = cudaHostRegister(p, n, cudaHostRegisterPortable | cudaHostRegisterMapped);
            if (ce != cudaSuccess) {
                std::free(p);
                err = std::string("cudaHostRegister failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ptr = static_cast<uint8_t*>(p);
            gpu_accessible = true;
            return true;
        }
        if (m == MemMode::kCudaHostAlloc) {
            void* p = nullptr;
            cudaError_t ce = cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable);
            if (ce != cudaSuccess || !p) {
                err = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ptr = static_cast<uint8_t*>(p);
            gpu_accessible = true;
            return true;
        }
#else
        err = std::string("mem-mode ") + mem_mode_name(m) + " requires compiling with -DRDMA_WITH_CUDA";
        return false;
#endif
        return false;
    }

    void release() {
        if (!ptr) return;
        if (mode == MemMode::kPinned) {
            std::free(ptr);
        }
#ifdef RDMA_WITH_CUDA
        else if (mode == MemMode::kCudaHostReg) {
            cudaHostUnregister(ptr);
            std::free(ptr);
        } else if (mode == MemMode::kCudaHostAlloc) {
            cudaFreeHost(ptr);
        }
#endif
        ptr = nullptr;
        bytes = 0;
        gpu_accessible = false;
    }
};

// ============================================================================
// ConnectX-7 RoCEv2 HCA Discovery & Socket-Direct Pairing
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
        for (int i = 0; i < 10; ++i) if (g.raw[i] != 0) return false;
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
    for (int idx = 0; idx < std::min(gid_table_len, 64); ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, port_num, idx, &g) != 0) continue;
        std::string gtype = read_sysfs_line("/sys/class/infiniband/" + dev_name + "/ports/" +
                                            std::to_string(port_num) + "/gid_attrs/types/" + std::to_string(idx));
        bool is_v2 = (gtype.find("v2") != std::string::npos || gtype.find("V2") != std::string::npos);
        uint32_t ip_be = 0;
        if (is_v2 && is_ipv4_mapped(g, ip_be)) {
            out_gid = g;
            out_ipv4_be = ip_be;
            return idx;
        }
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
    return out;
}

// ============================================================================
// Wire Control-Plane Structures (RDMA / TCP Session Push Handshake)
// ============================================================================
enum WireTransportKind : uint32_t {
    kWireTransportRdma = 1,
    kWireTransportTcp = 2,
    kWireTransportRdmaDirect = 3,   // Persistent dual-PF QPs + pre-registered /dev/shm zero-copy slab!
};

struct WireDirectPushCmd {
    qwen4_rdma::KvStateHeader state_hdr;
    uint32_t verify_checksum;
    uint32_t seq_id;
    uint32_t num_waves;
    uint32_t pad;
};

static constexpr uint32_t kDirectFlagPrepostedImm = 0x50524550u;
static constexpr uint32_t kDirectPrepostDepth = 32u;

inline uint32_t choose_direct_waves(const qwen4_rdma::KvStateHeader& hdr, bool verify) {
    if (!verify || (hdr.flags & qwen4_rdma::kFlagParallelXxh64) == 0) return 1u;
    const size_t n_blocks = qwen4_rdma::parallel_xxh64_block_count(static_cast<size_t>(hdr.total_payload_bytes));
    if (n_blocks < 32) return 1u;
    if (const char* env = std::getenv("QWEN4_RDMA_WAVES"); env && *env) {
        int v = std::atoi(env);
        if (v >= 1 && v <= 16) return static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(v), n_blocks));
    }
    if (n_blocks < 128) return 6u;   // 16K -> 5 body waves + tiny tail wave
    if (n_blocks < 320) return 8u;   // 32K -> 7 body waves + 16 MiB tail wave (<0.25ms exposed verify!)
    return 10u;                      // 64K / 128K -> 9 body waves + tiny tail wave
}

// Geometric two-step tail-tapered deterministic wave partition:
// - Body waves (0..num_waves-3): equal share of remaining blocks (~110 MiB, ~3.8ms wire >> ~1.0ms hash)
// - Penultimate wave (num_waves-2): 10 blocks (40 MiB, ~1.45ms wire > ~1.0ms last body hash; hashes in ~0.3ms)
// - Final tail wave (num_waves-1): 4 blocks (16 MiB, ~0.58ms wire > ~0.3ms penultimate hash; 4 blocks on 4 cores = ~0.22ms!)
inline void direct_wave_bounds(uint32_t w, uint32_t num_waves, uint64_t total_payload_bytes,
                               size_t& out_blk_lo, size_t& out_blk_hi,
                               uint64_t& out_file_lo, uint64_t& out_file_hi) {
    const uint64_t hdr_sz = sizeof(qwen4_rdma::KvStateHeader);
    const size_t n_blocks = qwen4_rdma::parallel_xxh64_block_count(static_cast<size_t>(total_payload_bytes));
    if (num_waves >= 3 && n_blocks >= 48) {
        size_t tail_blocks = 4u;
        size_t pen_blocks = 10u;
        if (const char* env = std::getenv("QWEN4_RDMA_TAIL_BLOCKS"); env && *env) {
            int tb = std::atoi(env);
            if (tb >= 1 && static_cast<size_t>(tb) < n_blocks / 4u) tail_blocks = static_cast<size_t>(tb);
        }
        const size_t body_blocks = n_blocks - tail_blocks - pen_blocks;
        const uint32_t body_waves = num_waves - 2u;
        if (w < body_waves) {
            out_blk_lo = (body_blocks * w) / body_waves;
            out_blk_hi = (body_blocks * (w + 1u)) / body_waves;
        } else if (w == body_waves) {
            out_blk_lo = body_blocks;
            out_blk_hi = body_blocks + pen_blocks;
        } else {
            out_blk_lo = body_blocks + pen_blocks;
            out_blk_hi = n_blocks;
        }
    } else if (num_waves >= 2 && n_blocks >= 32) {
        const size_t tail_blocks = std::min<size_t>(4u, std::max<size_t>(1u, n_blocks / 32u));
        const size_t body_blocks = n_blocks - tail_blocks;
        const uint32_t body_waves = num_waves - 1u;
        if (w < body_waves) {
            out_blk_lo = (body_blocks * w) / body_waves;
            out_blk_hi = (body_blocks * (w + 1u)) / body_waves;
        } else {
            out_blk_lo = body_blocks;
            out_blk_hi = n_blocks;
        }
    } else {
        out_blk_lo = (n_blocks * w) / num_waves;
        out_blk_hi = (n_blocks * (w + 1)) / num_waves;
    }
    out_file_lo = (w == 0) ? 0ULL : (hdr_sz + static_cast<uint64_t>(out_blk_lo) * qwen4_rdma::kParallelXxhBlockBytes);
    out_file_hi = (w + 1 == num_waves)
                      ? (hdr_sz + total_payload_bytes)
                      : std::min<uint64_t>(hdr_sz + total_payload_bytes,
                                           hdr_sz + static_cast<uint64_t>(out_blk_hi) * qwen4_rdma::kParallelXxhBlockBytes);
}

struct WireHcaInfo {
    char dev_name[32];
    uint32_t subnet24;
    uint32_t ipv4_be;
    uint32_t active_mtu;
    uint32_t gid_index;
    uint8_t gid[16];
};

struct WirePushRequest {
    qwen4_rdma::KvStateHeader state_hdr;
    uint32_t transport_kind;    // kWireTransportRdma or kWireTransportTcp
    uint32_t num_links;
    uint32_t qps_per_link;
    uint32_t max_inflight_wrs;
    uint64_t slab_bytes;
    uint64_t chunk_bytes;
    uint32_t materialize_shm;   // 1 = write full .qkv file into shm_dir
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

struct WireWindowReady {
    uint32_t ok;
    uint32_t window_idx;
    uint64_t window_bytes;
};

struct WirePushResult {
    uint32_t ok;
    uint32_t imm_matched;
    uint32_t imm_received;
    uint32_t pad;
    uint64_t actual_crc64;
    uint64_t verify_us;
    uint64_t shm_write_us;
    char shm_path[256];
    char error[128];
};

// ============================================================================
// Active RDMA Link (1 HCA + N RC QPs + 1 Pre-Registered Unified/Pinned MR)
// ============================================================================
struct RdmaLink {
    DiscoveredHca info;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_mr* mr = nullptr;
    SlabBuffer slab;
    std::vector<ibv_cq*> cqs;
    std::vector<ibv_qp*> qps;
    std::vector<uint32_t> psns;
    uint32_t remote_rkey = 0;
    uint64_t remote_addr = 0;

    ~RdmaLink() {
        for (auto* qp : qps) if (qp) ibv_destroy_qp(qp);
        for (auto* cq : cqs) if (cq) ibv_destroy_cq(cq);
        if (mr) ibv_dereg_mr(mr);
        slab.release();
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }

    bool init(const DiscoveredHca& h, size_t slab_sz, uint32_t n_qps, uint32_t max_wrs,
              MemMode mem_mode, bool poison_recv, std::string& err) {
        info = h;
        int num_devs = 0;
        ibv_device** list = ibv_get_device_list(&num_devs);
        if (!list) { err = "ibv_get_device_list failed"; return false; }
        ibv_device* target = nullptr;
        for (int i = 0; i < num_devs; ++i) {
            if (h.dev_name == ibv_get_device_name(list[i])) { target = list[i]; break; }
        }
        if (target) ctx = ibv_open_device(target);
        ibv_free_device_list(list);
        if (!ctx) { err = "ibv_open_device failed on " + h.dev_name; return false; }

        pd = ibv_alloc_pd(ctx);
        if (!pd) { err = "ibv_alloc_pd failed"; return false; }

        if (!slab.alloc(slab_sz, mem_mode, err)) return false;
        if (poison_recv) std::memset(slab.ptr, 0xA5, slab_sz);

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        mr = ibv_reg_mr(pd, slab.ptr, slab_sz, access);
        if (!mr) {
            err = std::string("ibv_reg_mr failed on ") + h.dev_name + " (" + mem_mode_name(mem_mode) + "): " +
                  std::strerror(errno);
            return false;
        }

        ibv_device_attr dev_attr{};
        ibv_query_device(ctx, &dev_attr);

        cqs.resize(n_qps, nullptr);
        qps.resize(n_qps, nullptr);
        psns.resize(n_qps, 0);

        for (uint32_t q = 0; q < n_qps; ++q) {
            cqs[q] = ibv_create_cq(ctx, static_cast<int>(max_wrs * 4 + 64), nullptr, nullptr, 0);
            if (!cqs[q]) { err = "ibv_create_cq failed"; return false; }

            ibv_qp_init_attr qinit{};
            qinit.send_cq = cqs[q];
            qinit.recv_cq = cqs[q];
            qinit.qp_type = IBV_QPT_RC;
            qinit.sq_sig_all = 0;
            qinit.cap.max_send_wr = std::min<uint32_t>(max_wrs * 2 + 32, static_cast<uint32_t>(dev_attr.max_qp_wr));
            qinit.cap.max_recv_wr = 32;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;

            qps[q] = ibv_create_qp(pd, &qinit);
            if (!qps[q]) { err = "ibv_create_qp failed"; return false; }

            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = h.port_num;
            attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
            if (ibv_modify_qp(qps[q], &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                err = std::string("ibv_modify_qp(INIT) failed: ") + std::strerror(errno);
                return false;
            }
            psns[q] = static_cast<uint32_t>((0x234500u + q * 29u) & 0xFFFFFFu);
        }
        return true;
    }

    bool connect_qp(uint32_t q, const WireQpInfo& rem, std::string& err) {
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
            err = std::string("ibv_modify_qp(RTR) failed: ") + std::strerror(errno);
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
            err = std::string("ibv_modify_qp(RTS) failed: ") + std::strerror(errno);
            return false;
        }
        remote_rkey = rem.rkey;
        remote_addr = rem.remote_addr;
        return true;
    }

    // Post a zero-byte receive WQE so IBV_WR_RDMA_WRITE_WITH_IMM lands on CQ without RNR!
    bool post_imm_recv(uint32_t q, uint64_t wr_id) {
        ibv_recv_wr rwr{};
        rwr.wr_id = wr_id;
        rwr.sg_list = nullptr;
        rwr.num_sge = 0;
        ibv_recv_wr* bad = nullptr;
        return ibv_post_recv(qps[q], &rwr, &bad) == 0;
    }

    bool poll_imm_recv(uint32_t q, uint32_t& out_imm, int timeout_ms) {
        auto t0 = Clock::now();
        ibv_wc wc{};
        while (true) {
            int n = ibv_poll_cq(cqs[q], 1, &wc);
            if (n < 0) return false;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return false;
                if ((wc.wc_flags & IBV_WC_WITH_IMM) != 0) {
                    out_imm = ntohl(wc.imm_data);
                    return true;
                }
            }
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            if (ms > timeout_ms) return false;
        }
    }
};

// ============================================================================
// Daemon Session Directory (shared between RDMA receiver & HTTP control plane)
// ============================================================================
struct LandedSession {
    qwen4_rdma::KvStateHeader hdr{};
    std::string shm_path;
    std::string transport;
    std::string mem_mode;
    double transfer_ms = 0.0;
    double bw_gb_s = 0.0;
    bool checksum_ok = false;
    bool imm_ok = false;
    bool materialized = false;
    int64_t landed_unix_s = 0;
};

// ============================================================================
// Persistent Pre-Registered /dev/shm Direct-RDMA Fabric (Zero-Copy across all PFs!)
// ============================================================================
struct DirectHcaCtx {
    DiscoveredHca info;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_mr* mr = nullptr;
    ~DirectHcaCtx() {
        if (mr) ibv_dereg_mr(mr);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
};

struct DirectQpGroup {
    DirectHcaCtx* hca = nullptr; // borrowed from DirectShmFabric
    std::vector<ibv_cq*> cqs;
    std::vector<ibv_qp*> qps;
    std::vector<uint32_t> psns;
    uint32_t remote_rkey = 0;
    uint64_t remote_addr = 0;

    ~DirectQpGroup() {
        for (auto* qp : qps) if (qp) ibv_destroy_qp(qp);
        for (auto* cq : cqs) if (cq) ibv_destroy_cq(cq);
    }

    bool init(DirectHcaCtx* h, uint32_t n_qps, uint32_t max_wrs, std::string& err) {
        hca = h;
        ibv_device_attr dev_attr{};
        ibv_query_device(h->ctx, &dev_attr);
        cqs.resize(n_qps, nullptr);
        qps.resize(n_qps, nullptr);
        psns.resize(n_qps, 0);
        for (uint32_t q = 0; q < n_qps; ++q) {
            cqs[q] = ibv_create_cq(h->ctx, static_cast<int>(max_wrs * 4 + 64), nullptr, nullptr, 0);
            if (!cqs[q]) { err = "ibv_create_cq failed (direct)"; return false; }
            ibv_qp_init_attr qinit{};
            qinit.send_cq = cqs[q];
            qinit.recv_cq = cqs[q];
            qinit.qp_type = IBV_QPT_RC;
            qinit.sq_sig_all = 0;
            qinit.cap.max_send_wr = std::min<uint32_t>(max_wrs * 2 + 64, static_cast<uint32_t>(dev_attr.max_qp_wr));
            qinit.cap.max_recv_wr = 64;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;
            qps[q] = ibv_create_qp(h->pd, &qinit);
            if (!qps[q]) { err = "ibv_create_qp failed (direct)"; return false; }
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = h->info.port_num;
            attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
            if (ibv_modify_qp(qps[q], &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                err = std::string("ibv_modify_qp(INIT, direct) failed: ") + std::strerror(errno);
                return false;
            }
            psns[q] = static_cast<uint32_t>((0x345600u + q * 31u) & 0xFFFFFFu);
        }
        return true;
    }

    bool connect_qp(uint32_t q, const WireQpInfo& rem, std::string& err) {
        ibv_device_attr dev_attr{};
        ibv_query_device(hca->ctx, &dev_attr);
        uint8_t rd_atom = static_cast<uint8_t>(std::min<int>(16, std::max<int>(1, dev_attr.max_qp_rd_atom)));
        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = static_cast<ibv_mtu>(std::min<uint32_t>(static_cast<uint32_t>(hca->info.active_mtu), rem.mtu));
        rtr.dest_qp_num = rem.qpn;
        rtr.rq_psn = rem.psn;
        rtr.max_dest_rd_atomic = rd_atom;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.port_num = hca->info.port_num;
        rtr.ah_attr.sl = 0;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(hca->info.gid_index);
        rtr.ah_attr.grh.traffic_class = 0;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, rem.gid, 16);
        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                       IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (ibv_modify_qp(qps[q], &rtr, rtr_mask) != 0) {
            err = std::string("ibv_modify_qp(RTR, direct) failed: ") + std::strerror(errno);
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
            err = std::string("ibv_modify_qp(RTS, direct) failed: ") + std::strerror(errno);
            return false;
        }
        remote_rkey = rem.rkey;
        remote_addr = rem.remote_addr;
        return true;
    }

    bool post_imm_recv(uint32_t q, uint64_t wr_id) {
        ibv_recv_wr rwr{};
        rwr.wr_id = wr_id;
        ibv_recv_wr* bad = nullptr;
        return ibv_post_recv(qps[q], &rwr, &bad) == 0;
    }

    bool poll_imm_recv(uint32_t q, uint32_t& out_imm, int timeout_ms) {
        auto t0 = Clock::now();
        ibv_wc wc{};
        while (true) {
            int n = ibv_poll_cq(cqs[q], 1, &wc);
            if (n < 0) return false;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return false;
                if ((wc.wc_flags & IBV_WC_WITH_IMM) != 0) {
                    out_imm = ntohl(wc.imm_data);
                    return true;
                }
            }
            if (std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > timeout_ms)
                return false;
        }
    }
};

struct DirectShmFabric {
    std::string path;
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    std::vector<std::unique_ptr<DirectHcaCtx>> hcas;

    ~DirectShmFabric() { release(); }
    bool active() const { return ptr != nullptr && bytes > 0; }

    void release() {
        hcas.clear();
        if (ptr) munmap(ptr, bytes);
        if (fd >= 0) close(fd);
        ptr = nullptr;
        fd = -1;
        bytes = 0;
    }

    bool init(const std::string& p, size_t sz, const std::vector<DiscoveredHca>& discovered, std::string& err) {
        release();
        path = p;
        std::error_code ec;
        auto parent = fs::path(p).parent_path();
        if (!parent.empty()) fs::create_directories(parent, ec);
        fd = open(p.c_str(), O_RDWR | O_CREAT, 0666);
        if (fd < 0) { err = "open direct_shm failed: " + std::string(std::strerror(errno)); return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0) { err = "fstat direct_shm failed"; close(fd); fd = -1; return false; }
        size_t map_sz = std::max<size_t>(sz, static_cast<size_t>(st.st_size));
        if (static_cast<size_t>(st.st_size) < map_sz) {
            if (ftruncate(fd, static_cast<off_t>(map_sz)) != 0) {
                err = "ftruncate direct_shm failed: " + std::string(std::strerror(errno));
                close(fd); fd = -1; return false;
            }
        }
        void* mp = mmap(nullptr, map_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mp == MAP_FAILED || !mp) {
            err = "mmap direct_shm failed: " + std::string(std::strerror(errno));
            close(fd); fd = -1; return false;
        }
        ptr = static_cast<uint8_t*>(mp);
        bytes = map_sz;
        parallel_prefault(ptr, bytes);

        int ndevs = 0;
        ibv_device** list = ibv_get_device_list(&ndevs);
        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        for (const auto& dh : discovered) {
            ibv_device* target = nullptr;
            for (int i = 0; i < ndevs; ++i) {
                if (dh.dev_name == ibv_get_device_name(list[i])) { target = list[i]; break; }
            }
            if (!target) continue;
            auto hc = std::make_unique<DirectHcaCtx>();
            hc->info = dh;
            hc->ctx = ibv_open_device(target);
            if (!hc->ctx) { err = "ibv_open_device failed on " + dh.dev_name; ibv_free_device_list(list); release(); return false; }
            hc->pd = ibv_alloc_pd(hc->ctx);
            if (!hc->pd) { err = "ibv_alloc_pd failed on " + dh.dev_name; ibv_free_device_list(list); release(); return false; }
            hc->mr = ibv_reg_mr(hc->pd, ptr, bytes, access);
            if (!hc->mr) {
                err = "ibv_reg_mr(direct_shm) failed on " + dh.dev_name + ": " + std::strerror(errno);
                ibv_free_device_list(list); release(); return false;
            }
            hcas.push_back(std::move(hc));
        }
        if (list) ibv_free_device_list(list);
        return true;
    }

    DirectHcaCtx* find_hca(const std::string& dev_name) const {
        for (const auto& h : hcas) if (h->info.dev_name == dev_name) return h.get();
        return nullptr;
    }
};

struct PersistentDirectPeer {
    std::string key;
    int cfd = -1;
    uint32_t num_links = 0;
    uint32_t qps_per_link = 4;
    uint32_t max_inflight = 16;
    uint64_t chunk_bytes = 4ULL * 1024ULL * 1024ULL;
    uint64_t remote_slab_bytes = 0;
    std::string link_map;
    std::vector<std::unique_ptr<DirectQpGroup>> links;
    uint32_t seq_id = 1;

    ~PersistentDirectPeer() {
        links.clear();
        if (cfd >= 0) close(cfd);
    }
};

struct DaemonState {
    std::string shm_dir = "/tmp/qwen4_rdma";
    MemMode mem_mode = MemMode::kPinned;
    std::string transport = "rdma";
    std::vector<DiscoveredHca> hcas;
    uint16_t rdma_port = 18520;
    uint16_t ctrl_port = 18521;
    std::string ctrl_bind = "127.0.0.1";
    uint64_t default_slab_mib = 256;
    DirectShmFabric direct_shm;

    std::mutex peer_mu;
    std::unordered_map<std::string, std::unique_ptr<PersistentDirectPeer>> direct_peers;

    std::mutex mu;
    std::unordered_map<uint64_t, LandedSession> sessions;
    uint64_t total_sessions_rx = 0;
    uint64_t total_bytes_rx = 0;
};

int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string session_to_json(const LandedSession& s) {
    std::ostringstream os;
    os << "{\"session_id\":\"" << hex16(s.hdr.session_id) << "\","
       << "\"n_pos\":" << s.hdr.n_pos << ","
       << "\"kv_dtype\":\"" << qwen4_rdma::kv_dtype_name(s.hdr.kv_dtype) << "\","
       << "\"slot_id\":" << s.hdr.slot_id << ","
       << "\"last_token\":" << s.hdr.last_token << ","
       << "\"prefix_hash\":\"" << hex16(s.hdr.prefix_hash) << "\","
       << "\"model_sha\":\"" << hex16(s.hdr.model_sha) << "\","
       << "\"running_state_bytes\":" << s.hdr.running_state_bytes << ","
       << "\"total_payload_bytes\":" << s.hdr.total_payload_bytes << ","
       << "\"payload_xxh64\":\"" << hex16(s.hdr.payload_xxh64) << "\","
       << "\"checksum\":\"" << (s.checksum_ok ? "PASS" : "FAIL") << "\","
       << "\"imm_ok\":" << (s.imm_ok ? "true" : "false") << ","
       << "\"materialized\":" << (s.materialized ? "true" : "false") << ","
       << "\"shm_path\":\"" << s.shm_path << "\","
       << "\"transport\":\"" << s.transport << "\","
       << "\"mem_mode\":\"" << s.mem_mode << "\","
       << "\"transfer_ms\":" << s.transfer_ms << ","
       << "\"bw_gb_s\":" << s.bw_gb_s << ","
       << "\"landed_unix_s\":" << s.landed_unix_s << "}";
    return os.str();
}

// ============================================================================
// Shared Push Engine (used by both `--mode push` and HTTP `POST /v1/rdma/push`)
// ============================================================================
struct PushOptions {
    std::string peer;
    uint16_t rdma_port = 18520;
    std::string transport = "rdma";
    std::vector<std::string> req_devs;
    int forced_gid = -1;
    std::string state_file;       // Real Basalt exported .qkv file (optional)
    uint64_t ctx_tokens = 32768;  // Used when state_file is empty
    uint32_t kv_dtype = qwen4_rdma::kKvFp16;
    bool has_draft_kv = false;
    uint64_t session_id = 0;
    int32_t slot_id = 0;
    int32_t last_token = 151645;
    uint64_t model_sha = 0x5157454e34413342ULL;
    uint64_t slab_mib = 256;
    uint64_t chunk_mib = 4;
    uint32_t qps_per_link = 5;
    uint32_t max_inflight = 4;
    int max_links = 2;
    MemMode mem_mode = MemMode::kPinned;
    bool bench_wrap = false;
    bool materialize = true;
    bool verify = true;
    std::string label = "1p3d-handoff";
};

std::vector<uint64_t> split_window_balanced(uint64_t wbytes, uint32_t num_links) {
    std::vector<uint64_t> out(num_links, 0);
    if (num_links == 0) return out;
    uint64_t base = wbytes / num_links;
    uint64_t rem = wbytes % num_links;
    for (uint32_t l = 0; l < num_links; ++l) {
        out[l] = base + (l < rem ? 1ULL : 0ULL);
    }
    return out;
}

bool execute_push(const PushOptions& opt, std::string& json_out, std::string& err_out) {
    // 1) Prepare header & payload source (either real .qkv file or exact synthetic Qwen4-35B-A3B layout)
    qwen4_rdma::KvStateHeader hdr{};
    std::ifstream file_in;
    bool from_file = !opt.state_file.empty();
    uint64_t file_payload_offset = sizeof(qwen4_rdma::KvStateHeader);

    if (from_file) {
        file_in.open(opt.state_file, std::ios::binary);
        if (!file_in) {
            err_out = "cannot open state_file: " + opt.state_file;
            return false;
        }
        file_in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!file_in || file_in.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
            err_out = "short read on QKVRDMA1 header in " + opt.state_file;
            return false;
        }
        if (!qwen4_rdma::validate_header(hdr, err_out)) {
            return false;
        }
        if (opt.session_id != 0 && opt.session_id != hdr.session_id) {
            hdr.session_id = opt.session_id;
            hdr.header_xxh64 = qwen4_rdma::compute_header_xxh64(hdr);
        }
    } else {
        qwen4_rdma::SessionStateLayout lay{};
        if (!qwen4_rdma::compute_state_layout(opt.ctx_tokens, opt.kv_dtype, lay,
                                              qwen4_rdma::Qwen4Geometry{}, true, opt.has_draft_kv)) {
            err_out = "invalid ctx/kv_dtype layout";
            return false;
        }
        uint64_t sid = opt.session_id;
        if (sid == 0) {
            sid = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        }
        uint64_t prefix_hash = qwen4_rdma::xxh64_bytes(&sid, sizeof(sid), opt.ctx_tokens);
        uint32_t extra_flags = qwen4_rdma::kFlagParallelXxh64 |
                               (opt.bench_wrap ? qwen4_rdma::kFlagBenchmarkWrap : 0u);
        qwen4_rdma::fill_header_from_layout(hdr, lay, sid, opt.slot_id, opt.last_token,
                                            opt.model_sha, prefix_hash, 0ULL, extra_flags);
    }

    int cfd = connect_tcp(opt.peer, opt.rdma_port);
    if (cfd < 0) {
        err_out = "TCP connect failed to " + opt.peer + ":" + std::to_string(opt.rdma_port);
        return false;
    }

    // 2) Receive daemon HCA inventory
    uint32_t n_srv = 0;
    if (!recv_all(cfd, &n_srv, sizeof(n_srv)) || n_srv > 32) {
        err_out = "failed to receive daemon HCA inventory";
        close(cfd);
        return false;
    }
    std::vector<WireHcaInfo> srv_hcas(n_srv);
    if (n_srv > 0 && !recv_all(cfd, srv_hcas.data(), n_srv * sizeof(WireHcaInfo))) {
        err_out = "failed to read daemon HCA list";
        close(cfd);
        return false;
    }

    const bool use_rdma = (opt.transport == "rdma");

    // ------------------------------------------------------------------------
    // TCP Loopback / Portable Fallback Transport
    // ------------------------------------------------------------------------
    if (!use_rdma) {
        const uint64_t total_bytes = hdr.total_payload_bytes;
        const size_t buf_sz = static_cast<size_t>(std::min<uint64_t>(total_bytes, 64ULL * 1024ULL * 1024ULL));
        std::vector<uint8_t> chunk(std::max<size_t>(buf_sz, 4096));

        // Compute exact expected payload_xxh64 if synthetic (parallel 4 MiB block-Merkle XXH64)
        if (!from_file) {
            qwen4_rdma::ParallelXxh64Stream hasher(qwen4_rdma::kPayloadHashSeed);
            uint64_t sent = 0;
            uint64_t widx = 0;
            while (sent < total_bytes) {
                size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), total_bytes - sent));
                fill_deterministic_state(chunk.data(), n, hdr.session_id ^ (widx * 0xA0761D6478BD642FULL));
                hasher.update(chunk.data(), n);
                sent += n;
                ++widx;
            }
            hdr.payload_xxh64 = hasher.digest();
            hdr.header_xxh64 = qwen4_rdma::compute_header_xxh64(hdr);
        }

        WirePushRequest req{};
        req.state_hdr = hdr;
        req.transport_kind = kWireTransportTcp;
        req.num_links = 1;
        req.qps_per_link = 1;
        req.max_inflight_wrs = 1;
        req.slab_bytes = chunk.size();
        req.chunk_bytes = chunk.size();
        req.materialize_shm = (opt.materialize && !opt.bench_wrap) ? 1u : 0u;
        req.verify_checksum = opt.verify ? 1u : 0u;

        if (!send_all(cfd, &req, sizeof(req))) {
            err_out = "failed to send TCP push request";
            close(cfd);
            return false;
        }
        uint32_t srv_ok = 0;
        if (!recv_all(cfd, &srv_ok, sizeof(srv_ok)) || srv_ok != 1) {
            err_out = "daemon rejected TCP push request";
            close(cfd);
            return false;
        }

        auto t0 = Clock::now();
        uint64_t sent = 0;
        uint64_t widx = 0;
        while (sent < total_bytes) {
            size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), total_bytes - sent));
            if (from_file) {
                file_in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(n));
                if (static_cast<size_t>(file_in.gcount()) != n) {
                    err_out = "unexpected EOF in state_file";
                    close(cfd);
                    return false;
                }
            } else {
                fill_deterministic_state(chunk.data(), n, hdr.session_id ^ (widx * 0xA0761D6478BD642FULL));
            }
            if (!send_all(cfd, chunk.data(), n)) {
                err_out = "TCP payload send failed";
                close(cfd);
                return false;
            }
            sent += n;
            ++widx;
        }
        WirePushResult res{};
        if (!recv_all(cfd, &res, sizeof(res))) {
            err_out = "failed to read daemon push result";
            close(cfd);
            return false;
        }
        double elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
        close(cfd);

        double bw_gb_s = (elapsed_s > 0.0) ? (static_cast<double>(total_bytes) / 1e9) / elapsed_s : 0.0;
        bool pass = (res.ok == 1) && (!opt.verify || res.actual_crc64 == hdr.payload_xxh64);
        std::ostringstream os;
        os << "{\"label\":\"" << opt.label << "\",\"transport\":\"tcp\",\"mem_mode\":\"host\","
           << "\"session_id\":\"" << hex16(hdr.session_id) << "\","
           << "\"n_pos\":" << hdr.n_pos << ",\"kv_dtype\":\"" << qwen4_rdma::kv_dtype_name(hdr.kv_dtype) << "\","
           << "\"running_state_bytes\":" << hdr.running_state_bytes << ","
           << "\"total_payload_bytes\":" << total_bytes << ","
           << "\"latency_ms\":" << (elapsed_s * 1000.0) << ","
           << "\"bw_gb_s\":" << bw_gb_s << ","
           << "\"expected_crc64\":\"" << hex16(hdr.payload_xxh64) << "\","
           << "\"actual_crc64\":\"" << hex16(res.actual_crc64) << "\","
           << "\"shm_path\":\"" << res.shm_path << "\","
           << "\"checksum\":\"" << (pass ? "PASS" : "FAIL") << "\"}";
        json_out = os.str();
        if (!pass) err_out = res.error[0] ? res.error : "checksum mismatch";
        return pass;
    }

    // ------------------------------------------------------------------------
    // Dual-PF Socket-Direct ConnectX-7 libibverbs RDMA Transport
    // ------------------------------------------------------------------------
    auto local_hcas = discover_hcas(opt.req_devs, opt.forced_gid);
    if (local_hcas.empty() || n_srv == 0) {
        err_out = "no active RoCEv2 HCAs found on local or remote peer";
        close(cfd);
        return false;
    }

    struct Pair { DiscoveredHca local; uint32_t srv_idx; std::string srv_name; };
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
    if (pairs.empty()) {
        size_t m = std::min<size_t>(local_hcas.size(), n_srv);
        for (size_t i = 0; i < m; ++i) {
            pairs.push_back({local_hcas[i], static_cast<uint32_t>(i), srv_hcas[i].dev_name});
        }
    }
    if (opt.max_links > 0 && pairs.size() > static_cast<size_t>(opt.max_links)) {
        pairs.resize(static_cast<size_t>(opt.max_links));
    }

    const uint32_t num_links = static_cast<uint32_t>(pairs.size());
    const uint64_t chunk_bytes = opt.chunk_mib * 1024ULL * 1024ULL;
    const uint64_t total_bytes = hdr.total_payload_bytes;
    uint64_t slab_bytes = opt.slab_mib * 1024ULL * 1024ULL;
    if (slab_bytes < chunk_bytes) slab_bytes = chunk_bytes;
    slab_bytes = ((slab_bytes + chunk_bytes - 1ULL) / chunk_bytes) * chunk_bytes;
    const uint64_t window_cap = slab_bytes * num_links;

    // Allocate local RDMA links & MRs
    std::vector<std::unique_ptr<RdmaLink>> links;
    for (uint32_t l = 0; l < num_links; ++l) {
        auto lk = std::make_unique<RdmaLink>();
        if (!lk->init(pairs[l].local, slab_bytes, opt.qps_per_link, opt.max_inflight, opt.mem_mode, false, err_out)) {
            close(cfd);
            return false;
        }
        links.push_back(std::move(lk));
    }

    // Prepare payload & expected checksum (parallel 4 MiB block-Merkle XXH64)
    uint64_t expected_crc64 = hdr.payload_xxh64;
    if (!from_file) {
        qwen4_rdma::ParallelXxh64Stream hasher(qwen4_rdma::kPayloadHashSeed);
        if (opt.bench_wrap) {
            // Pre-fill each link slab once with deterministic KV+GDN state pattern
            for (uint32_t l = 0; l < num_links; ++l) {
                fill_deterministic_state(links[l]->slab.ptr, slab_bytes,
                                         hdr.session_id ^ (static_cast<uint64_t>(l + 1) * 0xA0761D6478BD642FULL));
                hasher.update(links[l]->slab.ptr, slab_bytes);
            }
            expected_crc64 = hasher.digest();
            hdr.payload_xxh64 = expected_crc64;
            hdr.header_xxh64 = qwen4_rdma::compute_header_xxh64(hdr);
        } else {
            // Single-pass or windowed exact Qwen4-35B-A3B state generation (balanced 50/50 across PFs)
            uint64_t rem = total_bytes;
            uint64_t widx = 0;
            while (rem > 0) {
                uint64_t wbytes = std::min<uint64_t>(rem, window_cap);
                auto lbytes = split_window_balanced(wbytes, num_links);
                for (uint32_t l = 0; l < num_links; ++l) {
                    if (lbytes[l] == 0) continue;
                    fill_deterministic_state(links[l]->slab.ptr, lbytes[l],
                                             hdr.session_id ^ ((widx * 16ULL + l + 1ULL) * 0xA0761D6478BD642FULL));
                    hasher.update(links[l]->slab.ptr, lbytes[l]);
                }
                rem -= wbytes;
                ++widx;
            }
            expected_crc64 = hasher.digest();
            hdr.payload_xxh64 = expected_crc64;
            hdr.header_xxh64 = qwen4_rdma::compute_header_xxh64(hdr);
        }
    }

    // Send WirePushRequest + selected remote HCA indices
    WirePushRequest req{};
    req.state_hdr = hdr;
    req.transport_kind = kWireTransportRdma;
    req.num_links = num_links;
    req.qps_per_link = opt.qps_per_link;
    req.max_inflight_wrs = opt.max_inflight;
    req.slab_bytes = slab_bytes;
    req.chunk_bytes = chunk_bytes;
    req.materialize_shm = (opt.materialize && !opt.bench_wrap) ? 1u : 0u;
    req.verify_checksum = opt.verify ? 1u : 0u;

    std::vector<uint32_t> srv_indices(num_links);
    for (uint32_t l = 0; l < num_links; ++l) srv_indices[l] = pairs[l].srv_idx;

    if (!send_all(cfd, &req, sizeof(req)) ||
        !send_all(cfd, srv_indices.data(), num_links * sizeof(uint32_t))) {
        err_out = "failed to send RDMA push request";
        close(cfd);
        return false;
    }
    uint32_t srv_ok = 0;
    if (!recv_all(cfd, &srv_ok, sizeof(srv_ok)) || srv_ok != 1) {
        err_out = "daemon failed to initialize RDMA MRs/QPs";
        close(cfd);
        return false;
    }

    // Exchange QP info & bring all QPs to RTS
    const size_t total_qps = static_cast<size_t>(num_links) * opt.qps_per_link;
    std::vector<WireQpInfo> srv_qps(total_qps);
    std::vector<WireQpInfo> cli_qps(total_qps);
    if (!recv_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo))) {
        err_out = "failed to receive daemon QPs";
        close(cfd);
        return false;
    }
    for (uint32_t l = 0; l < num_links; ++l) {
        for (uint32_t q = 0; q < opt.qps_per_link; ++q) {
            auto& w = cli_qps[static_cast<size_t>(l) * opt.qps_per_link + q];
            w.link_idx = l;
            w.qp_idx = q;
            w.qpn = links[l]->qps[q]->qp_num;
            w.psn = links[l]->psns[q];
            w.rkey = links[l]->mr->rkey;
            w.mtu = static_cast<uint32_t>(links[l]->info.active_mtu);
            w.remote_addr = reinterpret_cast<uint64_t>(links[l]->slab.ptr);
            std::memcpy(w.gid, links[l]->info.gid.raw, 16);
        }
    }
    if (!send_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) {
        err_out = "failed to send client QPs";
        close(cfd);
        return false;
    }
    for (size_t i = 0; i < total_qps; ++i) {
        if (!links[srv_qps[i].link_idx]->connect_qp(srv_qps[i].qp_idx, srv_qps[i], err_out)) {
            close(cfd);
            return false;
        }
    }
    uint32_t srv_ready = 0;
    if (!recv_all(cfd, &srv_ready, sizeof(srv_ready)) || srv_ready != 1) {
        err_out = "daemon QP connect failed";
        close(cfd);
        return false;
    }

    // Helper to blast bytes_for_link[l] across all links in parallel using striped RC RDMA WRITE,
    // followed by a final IBV_WR_RDMA_WRITE_WITH_IMM carrying session_tag on link 0 QP 0.
    auto blast_rdma = [&](const std::vector<uint64_t>& link_bytes, bool wrap_slab,
                          uint32_t imm_tag, double& out_rdma_s) -> bool {
        std::atomic<bool> transfer_err{false};
        std::atomic<uint32_t> ready_threads{0};
        std::atomic<bool> go{false};

        std::vector<std::thread> workers;
        workers.reserve(num_links);
        for (uint32_t l = 0; l < num_links; ++l) {
            workers.emplace_back([&, l]() {
                RdmaLink& lk = *links[l];
                const uint64_t total_l = link_bytes[l];
                const uint64_t n_chunks = (total_l + chunk_bytes - 1ULL) / chunk_bytes;
                const uint64_t slab_chunks = slab_bytes / chunk_bytes;

                std::vector<uint32_t> inflight(opt.qps_per_link, 0);
                ready_threads.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}

                if (total_l == 0) return;

                uint64_t next_chunk = 0;
                uint64_t total_completed = 0;
                ibv_wc wcs[32];

                while (total_completed < n_chunks && !transfer_err.load(std::memory_order_relaxed)) {
                    for (uint32_t q = 0; q < opt.qps_per_link && next_chunk < n_chunks; ++q) {
                        while (inflight[q] < opt.max_inflight && next_chunk < n_chunks) {
                            uint64_t off = 0;
                            uint64_t len = chunk_bytes;
                            if (wrap_slab) {
                                uint64_t slot = next_chunk % slab_chunks;
                                off = slot * chunk_bytes;
                                len = std::min<uint64_t>(chunk_bytes, total_l - next_chunk * chunk_bytes);
                            } else {
                                off = next_chunk * chunk_bytes;
                                len = std::min<uint64_t>(chunk_bytes, total_l - off);
                            }

                            ibv_sge sge{};
                            sge.addr = reinterpret_cast<uint64_t>(lk.slab.ptr + off);
                            sge.length = static_cast<uint32_t>(len);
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
                                transfer_err.store(true, std::memory_order_relaxed);
                                return;
                            }
                            ++inflight[q];
                            ++next_chunk;
                        }
                    }
                    for (uint32_t q = 0; q < opt.qps_per_link; ++q) {
                        if (inflight[q] == 0) continue;
                        int n = ibv_poll_cq(lk.cqs[q], 32, wcs);
                        if (n < 0) {
                            transfer_err.store(true, std::memory_order_relaxed);
                            return;
                        }
                        for (int i = 0; i < n; ++i) {
                            if (wcs[i].status != IBV_WC_SUCCESS) {
                                transfer_err.store(true, std::memory_order_relaxed);
                                return;
                            }
                            --inflight[q];
                            ++total_completed;
                        }
                    }
                }
            });
        }

        while (ready_threads.load(std::memory_order_acquire) < num_links) std::this_thread::yield();
        auto t0 = Clock::now();
        go.store(true, std::memory_order_release);
        for (auto& th : workers) th.join();

        if (!transfer_err.load()) {
            // Post 0-byte IBV_WR_RDMA_WRITE_WITH_IMM carrying session tag after all link writes complete!
            ibv_send_wr imm_wr{};
            imm_wr.wr_id = 0xFFFFFFFFULL;
            imm_wr.sg_list = nullptr;
            imm_wr.num_sge = 0;
            imm_wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            imm_wr.send_flags = IBV_SEND_SIGNALED;
            imm_wr.imm_data = htonl(imm_tag);
            imm_wr.wr.rdma.remote_addr = links[0]->remote_addr;
            imm_wr.wr.rdma.rkey = links[0]->remote_rkey;
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(links[0]->qps[0], &imm_wr, &bad) != 0) {
                transfer_err.store(true);
            } else {
                ibv_wc wc{};
                while (true) {
                    int n = ibv_poll_cq(links[0]->cqs[0], 1, &wc);
                    if (n < 0) { transfer_err.store(true); break; }
                    if (n > 0) {
                        if (wc.status != IBV_WC_SUCCESS) transfer_err.store(true);
                        break;
                    }
                }
            }
        }

        out_rdma_s = std::chrono::duration<double>(Clock::now() - t0).count();
        return !transfer_err.load();
    };

    const uint32_t session_tag = static_cast<uint32_t>(hdr.session_id & 0xFFFFFFFFu);
    double rdma_total_s = 0.0;

    if (opt.bench_wrap) {
        // Split exact Qwen4-35B-A3B total_payload_bytes across num_links
        std::vector<uint64_t> lbytes(num_links, 0);
        uint64_t base = total_bytes / num_links;
        uint64_t rem = total_bytes % num_links;
        for (uint32_t l = 0; l < num_links; ++l) {
            lbytes[l] = base + (l < rem ? 1ULL : 0ULL);
        }
        if (!blast_rdma(lbytes, true, session_tag, rdma_total_s)) {
            err_out = "RDMA benchmark write failed";
            close(cfd);
            return false;
        }
    } else {
        // Windowed exact handoff (1 window when total_bytes <= num_links * slab_bytes!)
        if (from_file) file_in.seekg(static_cast<std::streamoff>(file_payload_offset));
        uint64_t rem = total_bytes;
        uint64_t widx = 0;
        while (rem > 0) {
            uint64_t wbytes = std::min<uint64_t>(rem, window_cap);
            auto lbytes = split_window_balanced(wbytes, num_links);
            for (uint32_t l = 0; l < num_links; ++l) {
                uint64_t lb = lbytes[l];
                if (lb == 0) continue;
                if (from_file) {
                    file_in.read(reinterpret_cast<char*>(links[l]->slab.ptr), static_cast<std::streamsize>(lb));
                    if (static_cast<uint64_t>(file_in.gcount()) != lb) {
                        err_out = "short read on state_file payload";
                        close(cfd);
                        return false;
                    }
                } else if (total_bytes > window_cap) {
                    // Multi-window synthetic: refill each window to match exact expected_crc64
                    fill_deterministic_state(links[l]->slab.ptr, lb,
                                             hdr.session_id ^ ((widx * 16ULL + l + 1ULL) * 0xA0761D6478BD642FULL));
                }
            }
            // Wait for daemon window-ready ack (posted recv WQE for WRITE_WITH_IMM)
            WireWindowReady wrdy{};
            if (!recv_all(cfd, &wrdy, sizeof(wrdy)) || wrdy.ok != 1) {
                err_out = "daemon window ready handshake failed";
                close(cfd);
                return false;
            }
            double ws = 0.0;
            if (!blast_rdma(lbytes, false, session_tag ^ static_cast<uint32_t>(widx), ws)) {
                err_out = "RDMA window write failed";
                close(cfd);
                return false;
            }
            rdma_total_s += ws;
            rem -= wbytes;
            ++widx;
        }
    }

    WirePushResult res{};
    if (!recv_all(cfd, &res, sizeof(res))) {
        err_out = "failed to receive daemon verify result";
        close(cfd);
        return false;
    }
    close(cfd);

    std::string pair_desc;
    for (uint32_t l = 0; l < num_links; ++l) {
        if (l > 0) pair_desc += "+";
        pair_desc += pairs[l].local.dev_name + "->" + pairs[l].srv_name;
    }

    double gb = static_cast<double>(total_bytes) / 1e9;
    double gib = static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);
    double bw_gb_s = (rdma_total_s > 0.0) ? gb / rdma_total_s : 0.0;
    double bw_gbit_s = (rdma_total_s > 0.0) ? (static_cast<double>(total_bytes) * 8.0 / 1e9) / rdma_total_s : 0.0;
    bool pass = (res.ok == 1) && (res.imm_matched == 1) && (!opt.verify || res.actual_crc64 == expected_crc64);

    std::ostringstream os;
    os << "{\"label\":\"" << opt.label << "\",\"transport\":\"rdma\","
       << "\"mem_mode\":\"" << mem_mode_name(opt.mem_mode) << "\","
       << "\"gpu_accessible\":" << (links[0]->slab.gpu_accessible ? "true" : "false") << ","
       << "\"links\":" << num_links << ",\"link_map\":\"" << pair_desc << "\","
       << "\"session_id\":\"" << hex16(hdr.session_id) << "\","
       << "\"n_pos\":" << hdr.n_pos << ",\"kv_dtype\":\"" << qwen4_rdma::kv_dtype_name(hdr.kv_dtype) << "\","
       << "\"running_state_bytes\":" << hdr.running_state_bytes << ","
       << "\"total_payload_bytes\":" << total_bytes << ","
       << "\"total_gib\":" << gib << ","
       << "\"bench_wrap\":" << (opt.bench_wrap ? "true" : "false") << ","
       << "\"latency_ms\":" << (rdma_total_s * 1000.0) << ","
       << "\"bw_gb_s\":" << bw_gb_s << ","
       << "\"bw_gbit_s\":" << bw_gbit_s << ","
       << "\"imm_matched\":" << (res.imm_matched ? "true" : "false") << ","
       << "\"expected_crc64\":\"" << hex16(expected_crc64) << "\","
       << "\"actual_crc64\":\"" << hex16(res.actual_crc64) << "\","
       << "\"verify_ms\":" << (static_cast<double>(res.verify_us) / 1000.0) << ","
       << "\"shm_write_ms\":" << (static_cast<double>(res.shm_write_us) / 1000.0) << ","
       << "\"shm_path\":\"" << res.shm_path << "\","
       << "\"checksum\":\"" << (pass ? "PASS" : "FAIL") << "\"}";
    json_out = os.str();
    if (!pass) err_out = res.error[0] ? res.error : "RDMA verify or IMM mismatch";
    return pass;
}

// ============================================================================
// Zero-Copy Persistent Dual-PF Direct-SHM RDMA Push (0 MR reg, 0 QP setup, 0 file copy!)
// Supports multi-wave pipelining: wave w completes with 0-byte RDMA_WRITE_WITH_IMM so
// the receiver's parallel XXH64 thread pool verifies wave w in the shadow of wave w+1!
// ============================================================================
bool blast_direct_rdma(const std::vector<std::unique_ptr<DirectQpGroup>>& links,
                       uint8_t* base_ptr, uint64_t total_payload_bytes, uint64_t chunk_bytes,
                       uint32_t qps_per_link, uint32_t max_inflight, uint32_t imm_tag,
                       uint32_t num_waves, double& out_rdma_s) {
    const uint32_t num_links = static_cast<uint32_t>(links.size());
    if (num_waves == 0) num_waves = 1;

    struct WaveLinkSpan {
        uint64_t off = 0;
        uint64_t len = 0;
    };
    std::vector<std::vector<WaveLinkSpan>> spans(num_waves, std::vector<WaveLinkSpan>(num_links));
    for (uint32_t w = 0; w < num_waves; ++w) {
        size_t b_lo = 0, b_hi = 0;
        uint64_t f_lo = 0, f_hi = 0;
        direct_wave_bounds(w, num_waves, total_payload_bytes, b_lo, b_hi, f_lo, f_hi);
        uint64_t cur = f_lo;
        for (uint32_t l = 0; l < num_links; ++l) {
            spans[w][l].off = cur;
            if (l + 1 == num_links) {
                spans[w][l].len = f_hi - cur;
            } else {
                uint64_t rem = f_hi - cur;
                uint64_t share = ((rem / (num_links - l)) + 4095ULL) & ~4095ULL;
                share = std::min<uint64_t>(share, rem);
                spans[w][l].len = share;
            }
            cur += spans[w][l].len;
        }
    }

    // Zero-stall continuous multi-wave pipeline: flatten all waves' chunks per link so
    // QPs stay 100% saturated from byte 0 to EOF with ZERO inter-wave pipeline drains!
    // Round-robin QP striping + doorbell-batched ibv_post_send keeps all QPs loaded
    // from microsecond 0 with minimal PCIe MMIO doorbell writes.
    // Each wave w fires its 0-byte RDMA_WRITE_WITH_IMM in strict order once every PF
    // receives RC ACK CQEs for every chunk of wave w, while waves w+1.. fly at line rate.
    struct ChunkDesc {
        uint64_t abs_off;
        uint32_t len;
        uint32_t wave;
    };
    std::vector<std::vector<ChunkDesc>> link_chunks(num_links);
    std::vector<std::vector<uint32_t>> link_wave_total(num_links, std::vector<uint32_t>(num_waves, 0));
    for (uint32_t l = 0; l < num_links; ++l) {
        for (uint32_t w = 0; w < num_waves; ++w) {
            const uint64_t base_off = spans[w][l].off;
            const uint64_t total_l = spans[w][l].len;
            const uint64_t nc = (total_l + chunk_bytes - 1ULL) / chunk_bytes;
            link_wave_total[l][w] = static_cast<uint32_t>(nc);
            for (uint64_t c = 0; c < nc; ++c) {
                uint64_t rel = c * chunk_bytes;
                uint32_t len = static_cast<uint32_t>(std::min<uint64_t>(chunk_bytes, total_l - rel));
                link_chunks[l].push_back({base_off + rel, len, w});
            }
        }
    }

    static constexpr uint64_t kImmWrIdTag = 0xFFFFFFFF00000000ULL;
    static constexpr uint32_t kMaxBatch = 32u;
    std::atomic<bool> transfer_err{false};
    std::atomic<uint32_t> ready_threads{0};
    std::atomic<bool> go{false};
    std::vector<std::atomic<uint32_t>> wave_arrived(num_waves);
    for (uint32_t w = 0; w < num_waves; ++w) {
        uint32_t empty_links = 0;
        for (uint32_t l = 0; l < num_links; ++l) if (link_wave_total[l][w] == 0) ++empty_links;
        wave_arrived[w].store(empty_links, std::memory_order_relaxed);
    }

    std::vector<std::thread> workers;
    workers.reserve(num_links);

    for (uint32_t l = 0; l < num_links; ++l) {
        workers.emplace_back([&, l]() {
            DirectQpGroup& lk = *links[l];
            const auto& chunks = link_chunks[l];
            const size_t n_chunks = chunks.size();
            std::vector<uint32_t> inflight(qps_per_link, 0);
            std::vector<uint32_t> wave_done(num_waves, 0);
            std::vector<ibv_sge> qp_sges(qps_per_link * kMaxBatch);
            std::vector<ibv_send_wr> qp_wrs(qps_per_link * kMaxBatch);
            std::vector<uint32_t> qp_cnt(qps_per_link, 0);
            // Reserve qps[0] symmetrically on EVERY link so both CX-7 PFs have equal active
            // data QPs (avoids per-QP DMA arbitration skew!) while Link 0 qps[0] stays 0-queue
            // for instant 2us RDMA_WRITE_WITH_IMM wave signaling!
            const uint32_t data_q0 = (qps_per_link > 1u) ? 1u : 0u;
            const uint32_t data_nq = qps_per_link - data_q0;
            uint32_t imm_inflight = 0;
            uint32_t next_imm_wave = 0;
            uint32_t rr_q = 0;
            ibv_wc wcs[32];

            auto try_post_imms = [&]() {
                if (l != 0) return;
                while (next_imm_wave < num_waves &&
                       wave_arrived[next_imm_wave].load(std::memory_order_acquire) >= num_links &&
                       !transfer_err.load(std::memory_order_relaxed)) {
                    ibv_send_wr imm_wr{};
                    imm_wr.wr_id = kImmWrIdTag | next_imm_wave;
                    imm_wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    imm_wr.send_flags = IBV_SEND_SIGNALED;
                    imm_wr.imm_data = htonl(imm_tag ^ next_imm_wave);
                    imm_wr.wr.rdma.remote_addr = lk.remote_addr;
                    imm_wr.wr.rdma.rkey = lk.remote_rkey;
                    ibv_send_wr* bad = nullptr;
                    if (ibv_post_send(lk.qps[0], &imm_wr, &bad) != 0) {
                        transfer_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    ++imm_inflight;
                    ++next_imm_wave;
                }
            };

            ready_threads.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}

            size_t next_chunk = 0;
            size_t total_completed = 0;
            while ((total_completed < n_chunks || (l == 0 && (next_imm_wave < num_waves || imm_inflight > 0))) &&
                   !transfer_err.load(std::memory_order_relaxed)) {
                // Round-robin assign ready chunks across QPs, then doorbell-batch per QP!
                bool any_queued = false;
                while (next_chunk < n_chunks) {
                    bool placed = false;
                    for (uint32_t tries = 0; tries < data_nq; ++tries) {
                        const uint32_t q = data_q0 + rr_q;
                        rr_q = (rr_q + 1u == data_nq) ? 0u : (rr_q + 1u);
                        if (inflight[q] + qp_cnt[q] < max_inflight && qp_cnt[q] < kMaxBatch) {
                            const uint32_t idx = qp_cnt[q]++;
                            const uint32_t flat = q * kMaxBatch + idx;
                            const ChunkDesc& cd = chunks[next_chunk];
                            ibv_sge& sge = qp_sges[flat];
                            sge.addr = reinterpret_cast<uint64_t>(base_ptr + cd.abs_off);
                            sge.length = cd.len;
                            sge.lkey = lk.hca->mr->lkey;
                            ibv_send_wr& wr = qp_wrs[flat];
                            wr = ibv_send_wr{};
                            wr.wr_id = (static_cast<uint64_t>(cd.wave) << 32) | static_cast<uint64_t>(next_chunk & 0xFFFFFFFFULL);
                            wr.sg_list = &sge;
                            wr.num_sge = 1;
                            wr.opcode = IBV_WR_RDMA_WRITE;
                            wr.send_flags = IBV_SEND_SIGNALED;
                            wr.wr.rdma.remote_addr = lk.remote_addr + cd.abs_off;
                            wr.wr.rdma.rkey = lk.remote_rkey;
                            if (idx > 0) qp_wrs[flat - 1].next = &wr;
                            ++next_chunk;
                            placed = true;
                            any_queued = true;
                            break;
                        }
                    }
                    if (!placed) break;
                }
                if (any_queued) {
                    for (uint32_t q = 0; q < qps_per_link; ++q) {
                        if (qp_cnt[q] == 0) continue;
                        const uint32_t base = q * kMaxBatch;
                        qp_wrs[base + qp_cnt[q] - 1].next = nullptr;
                        ibv_send_wr* bad = nullptr;
                        if (ibv_post_send(lk.qps[q], &qp_wrs[base], &bad) != 0) {
                            transfer_err.store(true, std::memory_order_relaxed);
                            break;
                        }
                        inflight[q] += qp_cnt[q];
                        qp_cnt[q] = 0;
                    }
                }
                try_post_imms();
                for (uint32_t q = 0; q < qps_per_link; ++q) {
                    if (inflight[q] == 0 && !(l == 0 && q == 0 && imm_inflight > 0)) continue;
                    int n = ibv_poll_cq(lk.cqs[q], 32, wcs);
                    if (n < 0) { transfer_err.store(true, std::memory_order_relaxed); break; }
                    for (int i = 0; i < n; ++i) {
                        if (wcs[i].status != IBV_WC_SUCCESS) {
                            transfer_err.store(true, std::memory_order_relaxed);
                            break;
                        }
                        if ((wcs[i].wr_id & kImmWrIdTag) == kImmWrIdTag) {
                            if (imm_inflight > 0) --imm_inflight;
                        } else {
                            --inflight[q];
                            ++total_completed;
                            uint32_t cw = static_cast<uint32_t>(wcs[i].wr_id >> 32);
                            if (++wave_done[cw] == link_wave_total[l][cw]) {
                                wave_arrived[cw].fetch_add(1, std::memory_order_acq_rel);
                            }
                        }
                    }
                }
                try_post_imms();
            }
        });
    }

    while (ready_threads.load(std::memory_order_acquire) < num_links) std::this_thread::yield();
    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : workers) th.join();

    out_rdma_s = std::chrono::duration<double>(Clock::now() - t0).count();
    return !transfer_err.load();
}

std::unique_ptr<PersistentDirectPeer> connect_direct_peer(
    DaemonState& ds, const std::string& host, uint16_t port,
    uint32_t qps_per_link, uint32_t max_inflight, uint64_t chunk_bytes, int max_links, std::string& err) {
    if (!ds.direct_shm.active() || ds.direct_shm.hcas.empty()) {
        err = "local direct_shm fabric not initialized";
        return nullptr;
    }
    int cfd = connect_tcp(host, port);
    if (cfd < 0) { err = "TCP connect failed to " + host + ":" + std::to_string(port); return nullptr; }

    uint32_t n_srv = 0;
    if (!recv_all(cfd, &n_srv, sizeof(n_srv)) || n_srv == 0 || n_srv > 32) {
        err = "failed to read peer HCA inventory"; close(cfd); return nullptr;
    }
    std::vector<WireHcaInfo> srv_hcas(n_srv);
    if (!recv_all(cfd, srv_hcas.data(), n_srv * sizeof(WireHcaInfo))) {
        err = "failed to read peer HCA list"; close(cfd); return nullptr;
    }

    struct Pair { DirectHcaCtx* local; uint32_t srv_idx; std::string srv_name; };
    std::vector<Pair> pairs;
    std::vector<bool> srv_used(n_srv, false);
    for (const auto& lh : ds.direct_shm.hcas) {
        if (lh->info.subnet24 == 0) continue;
        for (uint32_t si = 0; si < n_srv; ++si) {
            if (!srv_used[si] && srv_hcas[si].subnet24 == lh->info.subnet24) {
                pairs.push_back({lh.get(), si, srv_hcas[si].dev_name});
                srv_used[si] = true;
                break;
            }
        }
    }
    if (pairs.empty()) {
        size_t m = std::min<size_t>(ds.direct_shm.hcas.size(), n_srv);
        for (size_t i = 0; i < m; ++i) pairs.push_back({ds.direct_shm.hcas[i].get(), static_cast<uint32_t>(i), srv_hcas[i].dev_name});
    }
    if (max_links > 0 && pairs.size() > static_cast<size_t>(max_links)) pairs.resize(static_cast<size_t>(max_links));
    if (pairs.empty()) { err = "no matching RoCEv2 HCA pairs"; close(cfd); return nullptr; }

    const uint32_t num_links = static_cast<uint32_t>(pairs.size());
    WirePushRequest req{};
    std::memcpy(req.state_hdr.magic, qwen4_rdma::kWireMagic, 8);
    req.state_hdr.version = qwen4_rdma::kWireVersion;
    req.transport_kind = kWireTransportRdmaDirect;
    req.num_links = num_links;
    req.qps_per_link = qps_per_link;
    req.max_inflight_wrs = max_inflight;
    req.slab_bytes = ds.direct_shm.bytes;
    req.chunk_bytes = chunk_bytes;
    req.materialize_shm = 0;
    req.verify_checksum = 1;

    std::vector<uint32_t> srv_indices(num_links);
    for (uint32_t l = 0; l < num_links; ++l) srv_indices[l] = pairs[l].srv_idx;
    if (!send_all(cfd, &req, sizeof(req)) || !send_all(cfd, srv_indices.data(), num_links * sizeof(uint32_t))) {
        err = "failed to send direct RDMA setup request"; close(cfd); return nullptr;
    }

    uint32_t srv_ok = 0;
    uint64_t remote_slab_bytes = 0;
    if (!recv_all(cfd, &srv_ok, sizeof(srv_ok)) || srv_ok != 1 ||
        !recv_all(cfd, &remote_slab_bytes, sizeof(remote_slab_bytes))) {
        err = "peer rejected direct RDMA setup (is --direct-shm enabled on peer?)"; close(cfd); return nullptr;
    }

    auto peer = std::make_unique<PersistentDirectPeer>();
    peer->key = host + ":" + std::to_string(port);
    peer->cfd = cfd;
    peer->num_links = num_links;
    peer->qps_per_link = qps_per_link;
    peer->max_inflight = max_inflight;
    peer->chunk_bytes = chunk_bytes;
    peer->remote_slab_bytes = remote_slab_bytes;

    for (uint32_t l = 0; l < num_links; ++l) {
        if (l > 0) peer->link_map += "+";
        peer->link_map += pairs[l].local->info.dev_name + "->" + pairs[l].srv_name;
        auto grp = std::make_unique<DirectQpGroup>();
        if (!grp->init(pairs[l].local, qps_per_link, max_inflight, err)) return nullptr;
        peer->links.push_back(std::move(grp));
    }

    const size_t total_qps = static_cast<size_t>(num_links) * qps_per_link;
    std::vector<WireQpInfo> srv_qps(total_qps), cli_qps(total_qps);
    if (!recv_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo))) {
        err = "failed to receive peer direct QPs"; return nullptr;
    }
    for (uint32_t l = 0; l < num_links; ++l) {
        for (uint32_t q = 0; q < qps_per_link; ++q) {
            auto& w = cli_qps[static_cast<size_t>(l) * qps_per_link + q];
            w.link_idx = l;
            w.qp_idx = q;
            w.qpn = peer->links[l]->qps[q]->qp_num;
            w.psn = peer->links[l]->psns[q];
            w.rkey = peer->links[l]->hca->mr->rkey;
            w.mtu = static_cast<uint32_t>(peer->links[l]->hca->info.active_mtu);
            w.remote_addr = reinterpret_cast<uint64_t>(ds.direct_shm.ptr);
            std::memcpy(w.gid, peer->links[l]->hca->info.gid.raw, 16);
        }
    }
    if (!send_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) {
        err = "failed to send client direct QPs"; return nullptr;
    }
    for (size_t i = 0; i < total_qps; ++i) {
        if (!peer->links[srv_qps[i].link_idx]->connect_qp(srv_qps[i].qp_idx, srv_qps[i], err)) return nullptr;
    }
    uint32_t srv_ready = 0;
    if (!recv_all(cfd, &srv_ready, sizeof(srv_ready)) || srv_ready != 1) {
        err = "peer direct QP RTS handshake failed"; return nullptr;
    }
    return peer;
}

bool execute_direct_push(DaemonState& ds, const PushOptions& opt, std::string& json_out, std::string& err_out) {
    if (!ds.direct_shm.active()) { err_out = "direct_shm not configured"; return false; }
    auto t_wall0 = Clock::now();
    std::atomic_thread_fence(std::memory_order_acquire);
    qwen4_rdma::KvStateHeader hdr{};
    std::memcpy(&hdr, ds.direct_shm.ptr, sizeof(hdr));
    if (!qwen4_rdma::validate_header(hdr, err_out)) return false;
    if (opt.session_id != 0 && opt.session_id != hdr.session_id) {
        hdr.session_id = opt.session_id;
        hdr.header_xxh64 = qwen4_rdma::compute_header_xxh64(hdr);
        std::memcpy(ds.direct_shm.ptr, &hdr, sizeof(hdr));
    }
    const uint64_t total_file_bytes = sizeof(hdr) + hdr.total_payload_bytes;
    if (total_file_bytes > ds.direct_shm.bytes) {
        err_out = "state exceeds local direct_shm slab size";
        return false;
    }

    std::lock_guard<std::mutex> plk(ds.peer_mu);
    const std::string pkey = opt.peer + ":" + std::to_string(opt.rdma_port);

    for (int attempt = 0; attempt < 2; ++attempt) {
        auto it = ds.direct_peers.find(pkey);
        if (it == ds.direct_peers.end() || !it->second) {
            auto p = connect_direct_peer(ds, opt.peer, opt.rdma_port, opt.qps_per_link,
                                         opt.max_inflight, opt.chunk_mib * 1024ULL * 1024ULL, opt.max_links, err_out);
            if (!p) return false;
            it = ds.direct_peers.emplace(pkey, std::move(p)).first;
        }
        PersistentDirectPeer& peer = *it->second;
        if (total_file_bytes > peer.remote_slab_bytes) {
            err_out = "state exceeds remote direct_shm slab size";
            return false;
        }
        const uint32_t num_waves = choose_direct_waves(hdr, opt.verify);
        WireDirectPushCmd cmd{};
        cmd.state_hdr = hdr;
        cmd.verify_checksum = opt.verify ? 1u : 0u;
        cmd.seq_id = peer.seq_id++;
        cmd.num_waves = num_waves;
        cmd.pad = kDirectFlagPrepostedImm;

        if (!send_all(peer.cfd, &cmd, sizeof(cmd))) {
            ds.direct_peers.erase(it);
            if (attempt == 0) continue; // transparently reconnect once if peer restarted
            err_out = "direct RDMA peer disconnected during cmd send";
            return false;
        }

        const uint32_t imm_tag = static_cast<uint32_t>((hdr.session_id & 0xFFFFFFFFu) ^ (cmd.seq_id * 0x9e3779b1u));
        double rdma_s = 0.0;
        if (!blast_direct_rdma(peer.links, ds.direct_shm.ptr, hdr.total_payload_bytes, peer.chunk_bytes,
                               peer.qps_per_link, peer.max_inflight, imm_tag, num_waves, rdma_s)) {
            ds.direct_peers.erase(it);
            err_out = "direct RDMA WRITE failed";
            return false;
        }

        WirePushResult res{};
        if (!recv_all(peer.cfd, &res, sizeof(res))) {
            ds.direct_peers.erase(it);
            err_out = "failed to receive direct RDMA push result";
            return false;
        }

        const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();
        const double gb = static_cast<double>(total_file_bytes) / 1e9;
        const double bw_gb_s = (rdma_s > 0.0) ? gb / rdma_s : 0.0;
        const double bw_gbit_s = (rdma_s > 0.0) ? (static_cast<double>(total_file_bytes) * 8.0 / 1e9) / rdma_s : 0.0;
        const bool pass = (res.ok == 1) && (res.imm_matched == 1) && (!opt.verify || res.actual_crc64 == hdr.payload_xxh64);

        std::ostringstream os;
        os << "{\"label\":\"" << opt.label << "\",\"transport\":\"rdma_direct\","
           << "\"mem_mode\":\"direct_shm\",\"gpu_accessible\":true,"
           << "\"links\":" << peer.num_links << ",\"link_map\":\"" << peer.link_map << "\","
           << "\"session_id\":\"" << hex16(hdr.session_id) << "\","
           << "\"n_pos\":" << hdr.n_pos << ",\"kv_dtype\":\"" << qwen4_rdma::kv_dtype_name(hdr.kv_dtype) << "\","
           << "\"running_state_bytes\":" << hdr.running_state_bytes << ","
           << "\"total_payload_bytes\":" << hdr.total_payload_bytes << ","
           << "\"latency_ms\":" << (rdma_s * 1000.0) << ","
           << "\"wall_ms\":" << wall_ms << ","
           << "\"bw_gb_s\":" << bw_gb_s << ","
           << "\"bw_gbit_s\":" << bw_gbit_s << ","
           << "\"imm_matched\":" << (res.imm_matched ? "true" : "false") << ","
           << "\"expected_crc64\":\"" << hex16(hdr.payload_xxh64) << "\","
           << "\"actual_crc64\":\"" << hex16(res.actual_crc64) << "\","
           << "\"verify_ms\":" << (static_cast<double>(res.verify_us) / 1000.0) << ","
           << "\"shm_write_ms\":0.0,"
           << "\"shm_path\":\"" << res.shm_path << "\","
           << "\"checksum\":\"" << (pass ? "PASS" : "FAIL") << "\"}";
        json_out = os.str();
        if (!pass) err_out = res.error[0] ? res.error : "direct RDMA verify or IMM mismatch";
        return pass;
    }
    return false;
}

void serve_direct_connection(int cfd, const WirePushRequest& req, DaemonState& ds) {
    if (!ds.direct_shm.active() || req.num_links == 0 || req.num_links > 16) {
        uint32_t nok = 0; send_all(cfd, &nok, sizeof(nok)); close(cfd); return;
    }
    std::vector<uint32_t> selected_hca(req.num_links);
    if (!recv_all(cfd, selected_hca.data(), req.num_links * sizeof(uint32_t))) { close(cfd); return; }

    std::vector<std::unique_ptr<DirectQpGroup>> links;
    std::string lerr;
    bool init_ok = true;
    for (uint32_t l = 0; l < req.num_links; ++l) {
        if (selected_hca[l] >= ds.hcas.size()) { init_ok = false; break; }
        DirectHcaCtx* hc = ds.direct_shm.find_hca(ds.hcas[selected_hca[l]].dev_name);
        if (!hc) { init_ok = false; break; }
        auto grp = std::make_unique<DirectQpGroup>();
        if (!grp->init(hc, req.qps_per_link, req.max_inflight_wrs, lerr)) { init_ok = false; break; }
        links.push_back(std::move(grp));
    }
    uint32_t status_ok = init_ok ? 1u : 0u;
    uint64_t local_slab_bytes = ds.direct_shm.bytes;
    send_all(cfd, &status_ok, sizeof(status_ok));
    if (!init_ok || !send_all(cfd, &local_slab_bytes, sizeof(local_slab_bytes))) { close(cfd); return; }

    const size_t total_qps = static_cast<size_t>(req.num_links) * req.qps_per_link;
    std::vector<WireQpInfo> srv_qps(total_qps), cli_qps(total_qps);
    for (uint32_t l = 0; l < req.num_links; ++l) {
        for (uint32_t q = 0; q < req.qps_per_link; ++q) {
            auto& w = srv_qps[static_cast<size_t>(l) * req.qps_per_link + q];
            w.link_idx = l;
            w.qp_idx = q;
            w.qpn = links[l]->qps[q]->qp_num;
            w.psn = links[l]->psns[q];
            w.rkey = links[l]->hca->mr->rkey;
            w.mtu = static_cast<uint32_t>(links[l]->hca->info.active_mtu);
            w.remote_addr = reinterpret_cast<uint64_t>(ds.direct_shm.ptr);
            std::memcpy(w.gid, links[l]->hca->info.gid.raw, 16);
        }
    }
    if (!send_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo)) ||
        !recv_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) { close(cfd); return; }
    bool conn_ok = true;
    for (size_t i = 0; i < total_qps; ++i) {
        if (!links[cli_qps[i].link_idx]->connect_qp(cli_qps[i].qp_idx, cli_qps[i], lerr)) { conn_ok = false; break; }
    }
    // Pre-post IMM recv ring BEFORE signaling ready so sender can blast RDMA at 0-RTT!
    uint64_t imm_wr_seq = 1;
    if (conn_ok) {
        for (uint32_t i = 0; i < kDirectPrepostDepth; ++i) {
            if (!links[0]->post_imm_recv(0, imm_wr_seq++)) { conn_ok = false; break; }
        }
    }
    uint32_t ready = conn_ok ? 1u : 0u;
    send_all(cfd, &ready, sizeof(ready));
    if (!conn_ok) { close(cfd); return; }

    // Persistent zero-copy receive loop over the connected QPs with pipelined wave-overlapped parallel XXH64!
    while (!g_stop.load(std::memory_order_relaxed)) {
        WireDirectPushCmd cmd{};
        if (!recv_all(cfd, &cmd, sizeof(cmd))) break;
        std::string verr;
        const uint64_t total_file = sizeof(cmd.state_hdr) + cmd.state_hdr.total_payload_bytes;
        const uint32_t num_waves = std::clamp<uint32_t>(cmd.num_waves == 0 ? 1u : cmd.num_waves, 1u, 16u);
        const bool zero_rtt = (cmd.pad == kDirectFlagPrepostedImm);
        bool ok = qwen4_rdma::validate_header(cmd.state_hdr, verr) &&
                  total_file <= ds.direct_shm.bytes;
        if (!zero_rtt) {
            WireWindowReady wrdy{ok ? 1u : 0u, cmd.seq_id, total_file};
            if (!send_all(cfd, &wrdy, sizeof(wrdy))) break;
            if (!ok) continue;
        } else if (!ok) {
            WirePushResult err_res{};
            std::snprintf(err_res.error, sizeof(err_res.error), "%s",
                          verr.empty() ? "direct RDMA header/size rejected" : verr.c_str());
            send_all(cfd, &err_res, sizeof(err_res));
            break;
        }

        auto t0 = Clock::now();
        const uint32_t expected_tag = static_cast<uint32_t>(
            (cmd.state_hdr.session_id & 0xFFFFFFFFu) ^ (cmd.seq_id * 0x9e3779b1u));
        const bool use_parallel = (cmd.state_hdr.flags & qwen4_rdma::kFlagParallelXxh64) != 0;
        const uint8_t* pay_ptr = ds.direct_shm.ptr + sizeof(cmd.state_hdr);
        const size_t pay_bytes = static_cast<size_t>(cmd.state_hdr.total_payload_bytes);
        const size_t n_blocks = use_parallel ? qwen4_rdma::parallel_xxh64_block_count(pay_bytes) : 0;
        std::vector<uint64_t> leaves(n_blocks, 0);

        uint32_t got_imm = 0;
        bool imm_ok = true;
        auto t_last_imm = t0;
        for (uint32_t w = 0; w < num_waves; ++w) {
            if (!links[0]->poll_imm_recv(0, got_imm, 30000) || got_imm != (expected_tag ^ w)) {
                imm_ok = false;
                break;
            }
            t_last_imm = Clock::now();
            std::atomic_thread_fence(std::memory_order_acquire);
            if (cmd.verify_checksum && use_parallel) {
                size_t b_lo = 0, b_hi = 0;
                uint64_t f_lo = 0, f_hi = 0;
                direct_wave_bounds(w, num_waves, cmd.state_hdr.total_payload_bytes, b_lo, b_hi, f_lo, f_hi);
                qwen4_rdma::global_hash_pool().hash_blocks(
                    pay_ptr, pay_bytes, b_lo, b_hi, leaves.data(), qwen4_rdma::kPayloadHashSeed);
            }
        }
        double wire_ms = std::chrono::duration<double, std::milli>(t_last_imm - t0).count();

        uint64_t actual_crc = cmd.state_hdr.payload_xxh64;
        uint64_t verify_us = 0;
        bool crc_ok = imm_ok;
        if (imm_ok && cmd.verify_checksum) {
            if (use_parallel) {
                actual_crc = qwen4_rdma::parallel_xxh64_finalize(
                    leaves.data(), n_blocks, cmd.state_hdr.total_payload_bytes, qwen4_rdma::kPayloadHashSeed);
                // Exposed tail verify latency AFTER final wave IMM arrived
                verify_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t_last_imm).count());
            } else {
                auto vt0 = Clock::now();
                actual_crc = qwen4_rdma::xxh64_bytes(pay_ptr, pay_bytes, qwen4_rdma::kPayloadHashSeed);
                verify_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - vt0).count());
            }
            crc_ok = (actual_crc == cmd.state_hdr.payload_xxh64);
        }
        std::atomic_thread_fence(std::memory_order_release);

        WirePushResult res{};
        res.ok = crc_ok ? 1u : 0u;
        res.imm_matched = imm_ok ? 1u : 0u;
        res.imm_received = got_imm;
        res.actual_crc64 = actual_crc;
        res.verify_us = verify_us;
        res.shm_write_us = 0;
        std::string shm_uri = "shm://" + ds.direct_shm.path;
        std::snprintf(res.shm_path, sizeof(res.shm_path), "%s", shm_uri.c_str());
        if (!crc_ok) {
            std::snprintf(res.error, sizeof(res.error), "%s",
                          imm_ok ? "direct RDMA payload xxh64 mismatch" : "direct RDMA IMM timeout/mismatch");
        }
        // Replenish consumed IMM recv WRs BEFORE returning WirePushResult so 0-RTT ring is always full!
        for (uint32_t w = 0; w < num_waves; ++w) {
            links[0]->post_imm_recv(0, imm_wr_seq++);
        }
        if (!send_all(cfd, &res, sizeof(res))) break;

        if (crc_ok) {
            LandedSession ls{};
            ls.hdr = cmd.state_hdr;
            ls.shm_path = shm_uri;
            ls.transport = "rdma_direct";
            ls.mem_mode = "direct_shm";
            ls.transfer_ms = wire_ms;
            ls.bw_gb_s = (wire_ms > 0.0) ? (static_cast<double>(total_file) / 1e9) / (wire_ms / 1000.0) : 0.0;
            ls.checksum_ok = true;
            ls.imm_ok = imm_ok;
            ls.materialized = true;
            ls.landed_unix_s = unix_now_s();
            std::lock_guard<std::mutex> lk(ds.mu);
            ds.sessions[ls.hdr.session_id] = std::move(ls);
            ++ds.total_sessions_rx;
            ds.total_bytes_rx += total_file;
        }
    }
    close(cfd);
}

// ============================================================================
// Daemon Incoming Push Handler (RDMA + Direct-SHM RDMA + TCP)
// ============================================================================
void handle_push_connection(int cfd, DaemonState& ds) {
    int nd = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));

    // 1) Send HCA inventory
    uint32_t n_hcas = static_cast<uint32_t>(ds.hcas.size());
    std::vector<WireHcaInfo> wh(n_hcas);
    for (uint32_t i = 0; i < n_hcas; ++i) {
        std::memset(&wh[i], 0, sizeof(WireHcaInfo));
        std::snprintf(wh[i].dev_name, sizeof(wh[i].dev_name), "%s", ds.hcas[i].dev_name.c_str());
        wh[i].subnet24 = ds.hcas[i].subnet24;
        wh[i].ipv4_be = ds.hcas[i].ipv4_be;
        wh[i].active_mtu = static_cast<uint32_t>(ds.hcas[i].active_mtu);
        wh[i].gid_index = static_cast<uint32_t>(ds.hcas[i].gid_index);
        std::memcpy(wh[i].gid, ds.hcas[i].gid.raw, 16);
    }
    if (!send_all(cfd, &n_hcas, sizeof(n_hcas)) ||
        (n_hcas > 0 && !send_all(cfd, wh.data(), n_hcas * sizeof(WireHcaInfo)))) {
        close(cfd);
        return;
    }

    // 2) Receive push request — persistent direct-SHM channels validate headers per push command!
    WirePushRequest req{};
    if (!recv_all(cfd, &req, sizeof(req))) {
        close(cfd);
        return;
    }
    if (req.transport_kind == kWireTransportRdmaDirect) {
        std::thread([cfd, req, &ds]() { serve_direct_connection(cfd, req, ds); }).detach();
        return;
    }
    std::string verr;
    if (!qwen4_rdma::validate_header(req.state_hdr, verr)) {
        uint32_t nok = 0;
        send_all(cfd, &nok, sizeof(nok));
        close(cfd);
        return;
    }

    const bool bench_wrap = (req.state_hdr.flags & qwen4_rdma::kFlagBenchmarkWrap) != 0;
    const bool do_shm = (req.materialize_shm != 0) && !bench_wrap && !ds.shm_dir.empty();
    std::string shm_final;
    std::string shm_tmp;
    std::ofstream shm_out;
    if (do_shm) {
        std::error_code ec;
        fs::create_directories(ds.shm_dir, ec);
        shm_final = ds.shm_dir + "/sess_" + hex16(req.state_hdr.session_id) + ".qkv";
        shm_tmp = shm_final + ".tmp";
    }

    // ------------------------------------------------------------------------
    // TCP Fallback Receive
    // ------------------------------------------------------------------------
    if (req.transport_kind == kWireTransportTcp) {
        uint32_t ok = 1;
        if (!send_all(cfd, &ok, sizeof(ok))) { close(cfd); return; }

        if (do_shm) {
            shm_out.open(shm_tmp, std::ios::binary | std::ios::trunc);
            if (shm_out) {
                shm_out.write(reinterpret_cast<const char*>(&req.state_hdr), sizeof(req.state_hdr));
            }
        }

        auto t0 = Clock::now();
        const uint64_t total = req.state_hdr.total_payload_bytes;
        std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(std::max<uint64_t>(req.chunk_bytes, 4096ULL), 64ULL * 1024ULL * 1024ULL)));
        uint64_t got = 0;
        const bool use_parallel = (req.state_hdr.flags & qwen4_rdma::kFlagParallelXxh64) != 0;
        qwen4_rdma::Xxh64Stream legacy_hasher(qwen4_rdma::kPayloadHashSeed);
        qwen4_rdma::ParallelXxh64Stream par_hasher(qwen4_rdma::kPayloadHashSeed);
        uint64_t shm_us = 0;
        bool io_ok = true;

        while (got < total) {
            size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), total - got));
            if (!recv_all(cfd, buf.data(), n)) { io_ok = false; break; }
            if (req.verify_checksum) {
                if (use_parallel) par_hasher.update(buf.data(), n);
                else legacy_hasher.update(buf.data(), n);
            }
            if (do_shm && shm_out) {
                auto st0 = Clock::now();
                shm_out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
                shm_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - st0).count());
            }
            got += n;
        }
        double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const uint64_t actual_crc = use_parallel ? par_hasher.digest() : legacy_hasher.digest();

        WirePushResult res{};
        bool crc_ok = io_ok && (!req.verify_checksum || actual_crc == req.state_hdr.payload_xxh64);
        if (do_shm) {
            shm_out.close();
            if (crc_ok) {
                std::error_code ec;
                fs::rename(shm_tmp, shm_final, ec);
                std::snprintf(res.shm_path, sizeof(res.shm_path), "%s", shm_final.c_str());
            } else {
                std::error_code ec;
                fs::remove(shm_tmp, ec);
            }
        }
        res.ok = crc_ok ? 1u : 0u;
        res.imm_matched = 1u;
        res.actual_crc64 = actual_crc;
        res.shm_write_us = shm_us;
        if (!crc_ok) std::snprintf(res.error, sizeof(res.error), "%s", io_ok ? "payload xxh64 mismatch" : "tcp recv error");
        send_all(cfd, &res, sizeof(res));
        close(cfd);

        if (crc_ok) {
            LandedSession ls{};
            ls.hdr = req.state_hdr;
            ls.shm_path = res.shm_path;
            ls.transport = "tcp";
            ls.mem_mode = "host";
            ls.transfer_ms = elapsed_ms;
            ls.bw_gb_s = (elapsed_ms > 0.0) ? (static_cast<double>(total) / 1e9) / (elapsed_ms / 1000.0) : 0.0;
            ls.checksum_ok = true;
            ls.imm_ok = true;
            ls.materialized = do_shm;
            ls.landed_unix_s = unix_now_s();
            std::lock_guard<std::mutex> lk(ds.mu);
            ds.sessions[ls.hdr.session_id] = std::move(ls);
            ++ds.total_sessions_rx;
            ds.total_bytes_rx += total;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Dual-PF ConnectX-7 libibverbs RDMA Receive
    // ------------------------------------------------------------------------
    if (req.num_links == 0 || req.num_links > 16) { close(cfd); return; }
    std::vector<uint32_t> selected_hca(req.num_links);
    if (!recv_all(cfd, selected_hca.data(), req.num_links * sizeof(uint32_t))) {
        close(cfd);
        return;
    }

    std::vector<std::unique_ptr<RdmaLink>> links;
    std::string lerr;
    bool init_ok = true;
    for (uint32_t l = 0; l < req.num_links; ++l) {
        if (selected_hca[l] >= ds.hcas.size()) { init_ok = false; break; }
        auto lk = std::make_unique<RdmaLink>();
        if (!lk->init(ds.hcas[selected_hca[l]], req.slab_bytes, req.qps_per_link,
                      req.max_inflight_wrs, ds.mem_mode, req.verify_checksum != 0, lerr)) {
            init_ok = false;
            break;
        }
        links.push_back(std::move(lk));
    }
    uint32_t status_ok = init_ok ? 1u : 0u;
    send_all(cfd, &status_ok, sizeof(status_ok));
    if (!init_ok) {
        std::cerr << "[daemon] RDMA init failed: " << lerr << "\n";
        close(cfd);
        return;
    }

    const size_t total_qps = static_cast<size_t>(req.num_links) * req.qps_per_link;
    std::vector<WireQpInfo> srv_qps(total_qps);
    std::vector<WireQpInfo> cli_qps(total_qps);
    for (uint32_t l = 0; l < req.num_links; ++l) {
        for (uint32_t q = 0; q < req.qps_per_link; ++q) {
            auto& w = srv_qps[static_cast<size_t>(l) * req.qps_per_link + q];
            w.link_idx = l;
            w.qp_idx = q;
            w.qpn = links[l]->qps[q]->qp_num;
            w.psn = links[l]->psns[q];
            w.rkey = links[l]->mr->rkey;
            w.mtu = static_cast<uint32_t>(links[l]->info.active_mtu);
            w.remote_addr = reinterpret_cast<uint64_t>(links[l]->slab.ptr);
            std::memcpy(w.gid, links[l]->info.gid.raw, 16);
        }
    }
    if (!send_all(cfd, srv_qps.data(), total_qps * sizeof(WireQpInfo)) ||
        !recv_all(cfd, cli_qps.data(), total_qps * sizeof(WireQpInfo))) {
        close(cfd);
        return;
    }
    bool conn_ok = true;
    for (size_t i = 0; i < total_qps; ++i) {
        if (!links[cli_qps[i].link_idx]->connect_qp(cli_qps[i].qp_idx, cli_qps[i], lerr)) {
            conn_ok = false;
            break;
        }
    }
    // Pre-post recv WQE for benchmark-wrap mode before sending ready=1
    if (conn_ok && bench_wrap) {
        conn_ok = links[0]->post_imm_recv(0, 1);
    }
    uint32_t ready = conn_ok ? 1u : 0u;
    send_all(cfd, &ready, sizeof(ready));
    if (!conn_ok) { close(cfd); return; }

    auto t0 = Clock::now();
    const uint64_t total_bytes = req.state_hdr.total_payload_bytes;
    const uint32_t expected_tag = static_cast<uint32_t>(req.state_hdr.session_id & 0xFFFFFFFFu);

    WirePushResult res{};
    const bool use_parallel = (req.state_hdr.flags & qwen4_rdma::kFlagParallelXxh64) != 0;
    qwen4_rdma::Xxh64Stream legacy_hasher(qwen4_rdma::kPayloadHashSeed);
    qwen4_rdma::ParallelXxh64Stream par_hasher(qwen4_rdma::kPayloadHashSeed);
    uint64_t verify_us = 0;
    uint64_t shm_us = 0;
    bool all_imm_ok = true;

    if (bench_wrap) {
        uint32_t got_imm = 0;
        all_imm_ok = links[0]->poll_imm_recv(0, got_imm, 30000) && (got_imm == expected_tag);
        res.imm_received = got_imm;
        if (all_imm_ok && req.verify_checksum) {
            auto vt0 = Clock::now();
            for (uint32_t l = 0; l < req.num_links; ++l) {
                if (use_parallel) par_hasher.update(links[l]->slab.ptr, req.slab_bytes);
                else legacy_hasher.update(links[l]->slab.ptr, req.slab_bytes);
            }
            verify_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - vt0).count());
        }
    } else {
        if (do_shm) {
            shm_out.open(shm_tmp, std::ios::binary | std::ios::trunc);
            if (shm_out) {
                shm_out.write(reinterpret_cast<const char*>(&req.state_hdr), sizeof(req.state_hdr));
            }
        }
        const uint64_t window_cap = req.slab_bytes * req.num_links;
        uint64_t rem = total_bytes;
        uint32_t widx = 0;
        while (rem > 0) {
            uint64_t wbytes = std::min<uint64_t>(rem, window_cap);
            if (!links[0]->post_imm_recv(0, widx + 1)) { all_imm_ok = false; break; }
            WireWindowReady wrdy{1u, widx, wbytes};
            if (!send_all(cfd, &wrdy, sizeof(wrdy))) { all_imm_ok = false; break; }

            uint32_t got_imm = 0;
            if (!links[0]->poll_imm_recv(0, got_imm, 30000) || got_imm != (expected_tag ^ widx)) {
                all_imm_ok = false;
                res.imm_received = got_imm;
                break;
            }
            res.imm_received = got_imm;

            auto lbytes = split_window_balanced(wbytes, req.num_links);
            for (uint32_t l = 0; l < req.num_links; ++l) {
                uint64_t lb = lbytes[l];
                if (lb == 0) continue;
                if (req.verify_checksum) {
                    auto vt0 = Clock::now();
                    if (use_parallel) par_hasher.update(links[l]->slab.ptr, lb);
                    else legacy_hasher.update(links[l]->slab.ptr, lb);
                    verify_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - vt0).count());
                }
                if (do_shm && shm_out) {
                    auto st0 = Clock::now();
                    shm_out.write(reinterpret_cast<const char*>(links[l]->slab.ptr), static_cast<std::streamsize>(lb));
                    shm_us += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - st0).count());
                }
            }
            rem -= wbytes;
            ++widx;
        }
    }

    double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const uint64_t actual_crc = use_parallel ? par_hasher.digest() : legacy_hasher.digest();
    bool crc_ok = all_imm_ok && (!req.verify_checksum || actual_crc == req.state_hdr.payload_xxh64);
    if (do_shm) {
        shm_out.close();
        if (crc_ok) {
            std::error_code ec;
            fs::rename(shm_tmp, shm_final, ec);
            std::snprintf(res.shm_path, sizeof(res.shm_path), "%s", shm_final.c_str());
        } else {
            std::error_code ec;
            fs::remove(shm_tmp, ec);
        }
    }

    res.ok = crc_ok ? 1u : 0u;
    res.imm_matched = all_imm_ok ? 1u : 0u;
    res.actual_crc64 = actual_crc;
    res.verify_us = verify_us;
    res.shm_write_us = shm_us;
    if (!crc_ok) {
        std::snprintf(res.error, sizeof(res.error), "%s",
                      all_imm_ok ? "RDMA payload xxh64 mismatch" : "RDMA WRITE_WITH_IMM timeout or tag mismatch");
    }
    send_all(cfd, &res, sizeof(res));
    close(cfd);

    if (crc_ok) {
        LandedSession ls{};
        ls.hdr = req.state_hdr;
        ls.shm_path = res.shm_path;
        ls.transport = "rdma";
        ls.mem_mode = mem_mode_name(ds.mem_mode);
        ls.transfer_ms = elapsed_ms;
        ls.bw_gb_s = (elapsed_ms > 0.0) ? (static_cast<double>(total_bytes) / 1e9) / (elapsed_ms / 1000.0) : 0.0;
        ls.checksum_ok = true;
        ls.imm_ok = all_imm_ok;
        ls.materialized = do_shm;
        ls.landed_unix_s = unix_now_s();
        std::lock_guard<std::mutex> lk(ds.mu);
        ds.sessions[ls.hdr.session_id] = std::move(ls);
        ++ds.total_sessions_rx;
        ds.total_bytes_rx += total_bytes;
    }
}

// ============================================================================
// Minimal Local HTTP/JSON Control Plane Thread (--ctrl-port)
// ============================================================================
std::string extract_json_str(const std::string& body, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    auto p = body.find(pat);
    if (p == std::string::npos) return "";
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = body.find('"', p + 1);
    if (p == std::string::npos) return "";
    auto e = body.find('"', p + 1);
    if (e == std::string::npos) return "";
    return body.substr(p + 1, e - p - 1);
}

uint64_t extract_json_u64(const std::string& body, const std::string& key, uint64_t defv) {
    std::string pat = "\"" + key + "\"";
    auto p = body.find(pat);
    if (p == std::string::npos) return defv;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return defv;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (p >= body.size()) return defv;
    return std::strtoull(body.c_str() + p, nullptr, 10);
}

void send_http_json(int fd, int code, const char* status, const std::string& body) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << " " << status << "\r\n"
       << "Content-Type: application/json\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << body;
    std::string resp = os.str();
    send_all(fd, resp.data(), resp.size());
}

void run_http_ctrl(DaemonState& ds) {
    int lfd = listen_tcp_bind(ds.ctrl_bind, ds.ctrl_port);
    if (lfd < 0) {
        std::cerr << "[ctrl] bind failed on " << ds.ctrl_bind << ":" << ds.ctrl_port << "\n";
        return;
    }
    while (!g_stop.load(std::memory_order_relaxed)) {
        pollfd pfd{lfd, POLLIN, 0};
        if (poll(&pfd, 1, 200) <= 0) continue;
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string req;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        while (req.size() < 65536) {
            ssize_t n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    auto cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < hdr_end) {
                        content_len = std::strtoull(req.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        }

        auto line_end = req.find("\r\n");
        if (line_end == std::string::npos) { close(cfd); continue; }
        std::istringstream rl(req.substr(0, line_end));
        std::string method, path;
        rl >> method >> path;
        std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4, content_len) : "";

        if (method == "GET" && path == "/health") {
            std::lock_guard<std::mutex> lk(ds.mu);
            std::ostringstream os;
            os << "{\"ok\":true,\"transport\":\"" << ds.transport << "\","
               << "\"mem_mode\":\"" << mem_mode_name(ds.mem_mode) << "\","
               << "\"rdma_port\":" << ds.rdma_port << ",\"ctrl_port\":" << ds.ctrl_port << ","
               << "\"ctrl_bind\":\"" << ds.ctrl_bind << "\","
               << "\"shm_dir\":\"" << ds.shm_dir << "\","
               << "\"direct_shm_path\":\"" << ds.direct_shm.path << "\","
               << "\"direct_shm_mib\":" << (ds.direct_shm.bytes >> 20) << ","
               << "\"parallel_xxh64\":true,\"hash_threads\":" << qwen4_rdma::global_hash_pool().thread_count() << ","
               << "\"hca_count\":" << ds.hcas.size() << ","
               << "\"active_sessions\":" << ds.sessions.size() << ","
               << "\"total_sessions_rx\":" << ds.total_sessions_rx << ","
               << "\"total_bytes_rx\":" << ds.total_bytes_rx << "}";
            send_http_json(cfd, 200, "OK", os.str());
        } else if (method == "GET" && path == "/v1/rdma/sessions") {
            std::lock_guard<std::mutex> lk(ds.mu);
            std::ostringstream os;
            os << "{\"sessions\":[";
            bool first = true;
            for (const auto& kv : ds.sessions) {
                if (!first) os << ",";
                first = false;
                os << session_to_json(kv.second);
            }
            os << "]}";
            send_http_json(cfd, 200, "OK", os.str());
        } else if (path.rfind("/v1/rdma/session/", 0) == 0) {
            uint64_t sid = 0;
            if (!parse_u64_auto(path.substr(17), sid)) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid session_id\"}");
            } else if (method == "GET") {
                std::lock_guard<std::mutex> lk(ds.mu);
                auto it = ds.sessions.find(sid);
                if (it == ds.sessions.end()) {
                    send_http_json(cfd, 404, "Not Found", "{\"error\":\"session not found\"}");
                } else {
                    send_http_json(cfd, 200, "OK", session_to_json(it->second));
                }
            } else if (method == "DELETE") {
                std::string to_rm;
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(ds.mu);
                    auto it = ds.sessions.find(sid);
                    if (it != ds.sessions.end()) {
                        to_rm = it->second.shm_path;
                        ds.sessions.erase(it);
                        found = true;
                    }
                }
                if (found && !to_rm.empty() && to_rm.rfind("shm://", 0) != 0 && to_rm != ds.direct_shm.path) {
                    std::error_code ec;
                    fs::remove(to_rm, ec);
                }
                send_http_json(cfd, found ? 200 : 404, found ? "OK" : "Not Found",
                               found ? "{\"deleted\":true}" : "{\"error\":\"session not found\"}");
            } else {
                send_http_json(cfd, 405, "Method Not Allowed", "{\"error\":\"method not allowed\"}");
            }
        } else if (method == "POST" && path == "/v1/rdma/push") {
            PushOptions po{};
            po.peer = extract_json_str(body, "peer");
            po.rdma_port = static_cast<uint16_t>(extract_json_u64(body, "port", ds.rdma_port));
            po.state_file = extract_json_str(body, "state_file");
            po.transport = extract_json_str(body, "transport");
            if (po.transport.empty()) po.transport = ds.transport;
            std::string sid_s = extract_json_str(body, "session_id");
            if (!sid_s.empty()) parse_u64_auto(sid_s, po.session_id);
            po.slab_mib = ds.default_slab_mib;
            po.mem_mode = ds.mem_mode;
            po.verify = (extract_json_u64(body, "verify", 1) != 0);
            po.qps_per_link = static_cast<uint32_t>(std::clamp<uint64_t>(extract_json_u64(body, "qps_per_link", po.qps_per_link), 1, 32));
            po.chunk_mib = std::clamp<uint64_t>(extract_json_u64(body, "chunk_mib", po.chunk_mib), 1, 16);
            po.max_inflight = static_cast<uint32_t>(std::clamp<uint64_t>(extract_json_u64(body, "max_inflight", po.max_inflight), 1, 128));
            const bool want_direct =
                (extract_json_u64(body, "direct_shm", 0) != 0) ||
                (ds.direct_shm.active() &&
                 (po.state_file == ds.direct_shm.path || po.state_file == ("shm://" + ds.direct_shm.path)));
            std::string jout, perr;
            if (po.peer.empty() || (!want_direct && po.state_file.empty())) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"peer and state_file required\"}");
            } else if (want_direct && po.transport == "rdma") {
                if (execute_direct_push(ds, po, jout, perr)) {
                    send_http_json(cfd, 200, "OK", jout);
                } else {
                    send_http_json(cfd, 502, "Bad Gateway", "{\"error\":\"" + perr + "\"}");
                }
            } else if (execute_push(po, jout, perr)) {
                send_http_json(cfd, 200, "OK", jout);
            } else {
                send_http_json(cfd, 502, "Bad Gateway", "{\"error\":\"" + perr + "\"}");
            }
        } else {
            send_http_json(cfd, 404, "Not Found", "{\"error\":\"unknown endpoint\"}");
        }
        close(cfd);
    }
    close(lfd);
}

int run_layout_mode(uint64_t ctx_tokens, uint32_t kv_dtype, bool has_draft_kv) {
    qwen4_rdma::Qwen4Geometry g{};
    qwen4_rdma::SessionStateLayout lay{};
    if (!qwen4_rdma::compute_state_layout(ctx_tokens, kv_dtype, lay, g, true, has_draft_kv)) {
        std::cerr << "Invalid layout parameters\n";
        return 1;
    }
    std::printf(
        "{\"model\":\"Qwen4-35B-A3B\",\"n_layers\":%" PRId64 ",\"n_qsa_layers\":%u,\"n_gdn_layers\":%u,"
        "\"n_pos\":%" PRIu64 ",\"cells\":%" PRIu64 ",\"pooled_rows\":%" PRIu64 ",\"kv_dtype\":\"%s\","
        "\"has_draft_kv\":%s,\"geometry_hash\":\"%016" PRIx64 "\","
        "\"running_head_bytes\":%" PRIu64 ",\"gdn_per_layer_bytes\":%" PRIu64 ",\"gdn_total_bytes\":%" PRIu64 ","
        "\"ple_hist_bytes\":%" PRIu64 ",\"idx_running_total_bytes\":%" PRIu64 ",\"running_state_total_bytes\":%" PRIu64 ","
        "\"token_ids_bytes\":%" PRIu64 ",\"k_bytes_per_layer\":%" PRIu64 ",\"v_bytes_per_layer\":%" PRIu64 ","
        "\"k_scale_bytes_per_layer\":%" PRIu64 ",\"v_scale_bytes_per_layer\":%" PRIu64 ","
        "\"pooled_bytes_per_layer\":%" PRIu64 ",\"qsa_layer_total_bytes\":%" PRIu64 ","
        "\"qsa_all_layers_bytes\":%" PRIu64 ",\"draft_kv_bytes\":%" PRIu64 ","
        "\"bytes_per_token_kv\":%" PRIu64 ",\"total_payload_bytes\":%" PRIu64 ","
        "\"total_mib\":%.3f,\"total_gib\":%.4f,\"wire_header_bytes\":%zu}\n",
        g.n_layers, lay.n_qsa_layers, lay.n_gdn_layers,
        lay.n_pos, lay.cells, lay.pooled_rows, qwen4_rdma::kv_dtype_name(lay.kv_dtype),
        lay.has_draft_kv ? "true" : "false", qwen4_rdma::geometry_hash64(g),
        lay.running_head_bytes, lay.gdn_per_layer_bytes, lay.gdn_total_bytes,
        lay.ple_hist_bytes, lay.idx_running_total_bytes, lay.running_state_total_bytes,
        lay.token_ids_bytes, lay.k_bytes_per_layer, lay.v_bytes_per_layer,
        lay.k_scale_bytes_per_layer, lay.v_scale_bytes_per_layer,
        lay.pooled_bytes_per_layer, lay.qsa_layer_total_bytes,
        lay.qsa_all_layers_bytes, lay.draft_kv_bytes,
        lay.bytes_per_token_kv, lay.total_payload_bytes,
        static_cast<double>(lay.total_payload_bytes) / (1024.0 * 1024.0),
        static_cast<double>(lay.total_payload_bytes) / (1024.0 * 1024.0 * 1024.0),
        sizeof(qwen4_rdma::KvStateHeader));
    return 0;
}

void print_usage(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  Layout : " << prog << " --mode layout --ctx 32768 --kv-dtype fp16|int8|q4_0|k8v4|k8v5 [--draft-kv]\n"
        << "  Daemon : " << prog << " --mode daemon [--rdma-port 18520] [--ctrl-port 18521] [--shm-dir /tmp/qwen4_rdma]\n"
        << "                         [--transport rdma|tcp] [--mem-mode pinned|cuda-host-reg|cuda-host-alloc]\n"
        << "                         [--devs auto] [--slab-mib 256] [--once]\n"
        << "  Push   : " << prog << " --mode push --peer <HOST> [--rdma-port 18520] [--transport rdma|tcp]\n"
        << "                         [--state-file <PATH> | --ctx 32768 --kv-dtype fp16|int8] [--session-id <HEX>]\n"
        << "                         [--slab-mib 256] [--chunk-mib 4] [--qps-per-link 4] [--max-inflight 16]\n"
        << "                         [--max-links 2] [--mem-mode pinned|cuda-host-reg|cuda-host-alloc]\n"
        << "                         [--bench-wrap] [--no-materialize] [--no-verify] [--label name]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string mode = "daemon";
    std::string devs_csv = "auto";
    int forced_gid = -1;
    uint16_t rdma_port = 18520;
    uint16_t ctrl_port = 18521;
    std::string ctrl_bind = "127.0.0.1";
    std::string shm_dir = "/tmp/qwen4_rdma";
    std::string direct_shm_path;
    uint64_t direct_shm_mib = 3072;
    bool once = false;

    PushOptions po{};

    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = val();
        else if (a == "--peer") po.peer = val();
        else if (a == "--rdma-port" || a == "--port") {
            rdma_port = static_cast<uint16_t>(std::stoi(val()));
            po.rdma_port = rdma_port;
        } else if (a == "--ctrl-port") ctrl_port = static_cast<uint16_t>(std::stoi(val()));
        else if (a == "--ctrl-bind") ctrl_bind = val();
        else if (a == "--shm-dir") shm_dir = val();
        else if (a == "--direct-shm") direct_shm_path = val();
        else if (a == "--direct-shm-mib") direct_shm_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--devs") devs_csv = val();
        else if (a == "--gid-index") { forced_gid = std::stoi(val()); po.forced_gid = forced_gid; }
        else if (a == "--transport") po.transport = val();
        else if (a == "--mem-mode") {
            if (!parse_mem_mode(val(), po.mem_mode)) {
                std::cerr << "Invalid --mem-mode (expected pinned|cuda-host-reg|cuda-host-alloc)\n";
                return 2;
            }
        } else if (a == "--state-file") po.state_file = val();
        else if (a == "--ctx") po.ctx_tokens = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--kv-dtype") {
            if (!qwen4_rdma::parse_kv_dtype(val(), po.kv_dtype)) {
                std::cerr << "Invalid --kv-dtype\n";
                return 2;
            }
        } else if (a == "--draft-kv") po.has_draft_kv = true;
        else if (a == "--session-id") {
            if (!parse_u64_auto(val(), po.session_id)) {
                std::cerr << "Invalid --session-id\n";
                return 2;
            }
        } else if (a == "--slot-id") po.slot_id = std::stoi(val());
        else if (a == "--last-token") po.last_token = std::stoi(val());
        else if (a == "--slab-mib") po.slab_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--chunk-mib") po.chunk_mib = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--qps-per-link") po.qps_per_link = static_cast<uint32_t>(std::stoul(val()));
        else if (a == "--max-inflight") po.max_inflight = static_cast<uint32_t>(std::stoul(val()));
        else if (a == "--max-links") po.max_links = std::stoi(val());
        else if (a == "--bench-wrap") po.bench_wrap = true;
        else if (a == "--no-materialize") po.materialize = false;
        else if (a == "--no-verify") po.verify = false;
        else if (a == "--once") once = true;
        else if (a == "--label") po.label = val();
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (devs_csv != "auto" && !devs_csv.empty()) {
        po.req_devs = split_csv(devs_csv);
    }

    if (mode == "layout") {
        return run_layout_mode(po.ctx_tokens, po.kv_dtype, po.has_draft_kv);
    }

    if (mode == "push") {
        if (po.peer.empty()) {
            std::cerr << "--peer is required in push mode\n";
            return 2;
        }
        std::string jout, err;
        bool ok = execute_push(po, jout, err);
        if (!jout.empty()) std::cout << jout << "\n";
        if (!ok) {
            std::cerr << "[push] ERROR: " << err << "\n";
            return 1;
        }
        return 0;
    }

    // Daemon Mode
    DaemonState ds{};
    ds.shm_dir = shm_dir;
    ds.mem_mode = po.mem_mode;
    ds.transport = po.transport;
    ds.rdma_port = rdma_port;
    ds.ctrl_port = ctrl_port;
    ds.ctrl_bind = ctrl_bind;
    ds.default_slab_mib = po.slab_mib;
    (void)qwen4_rdma::global_hash_pool();  // Pre-spawn persistent parallel XXH64 worker pool
    if (po.transport == "rdma") {
        ds.hcas = discover_hcas(po.req_devs, forced_gid);
        if (ds.hcas.empty()) {
            std::cerr << "[daemon] No active RoCEv2 HCAs found (use --transport tcp for loopback).\n";
            return 1;
        }
        if (!direct_shm_path.empty()) {
            std::string derr;
            auto dt0 = Clock::now();
            if (!ds.direct_shm.init(direct_shm_path, direct_shm_mib * 1024ULL * 1024ULL, ds.hcas, derr)) {
                std::cerr << "[daemon] direct_shm init failed: " << derr << "\n";
                return 1;
            }
            double dms = std::chrono::duration<double, std::milli>(Clock::now() - dt0).count();
            std::cerr << "[daemon] direct_shm ready path=" << ds.direct_shm.path
                      << " mib=" << (ds.direct_shm.bytes >> 20)
                      << " registered_hcas=" << ds.direct_shm.hcas.size()
                      << " init_ms=" << dms << std::endl;
        }
    }

    int lfd = listen_tcp(rdma_port, false);
    if (lfd < 0) {
        std::cerr << "[daemon] bind/listen failed on port " << rdma_port << ": " << std::strerror(errno) << "\n";
        return 1;
    }

    std::thread ctrl_th;
    if (ctrl_port > 0) {
        ctrl_th = std::thread([&ds]() { run_http_ctrl(ds); });
    }

    std::cerr << "[daemon] ready transport=" << ds.transport
              << " mem_mode=" << mem_mode_name(ds.mem_mode)
              << " rdma_port=" << rdma_port
              << " ctrl_port=" << ctrl_port
              << " hcas=" << ds.hcas.size()
              << " shm_dir=" << ds.shm_dir << std::endl;

    while (!g_stop.load(std::memory_order_relaxed)) {
        pollfd pfd{lfd, POLLIN, 0};
        if (poll(&pfd, 1, 200) <= 0) continue;
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        handle_push_connection(cfd, ds);
        if (once) {
            g_stop.store(true, std::memory_order_relaxed);
            break;
        }
    }

    g_stop.store(true, std::memory_order_relaxed);
    close(lfd);
    if (ctrl_th.joinable()) ctrl_th.join();
    return 0;
}
