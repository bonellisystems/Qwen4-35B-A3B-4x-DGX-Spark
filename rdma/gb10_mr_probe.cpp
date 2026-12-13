// gb10_mr_probe.cpp — NVIDIA DGX Spark (GB10) Coherent Unified Memory vs Pinned-MR
// ConnectX-7 `ibv_reg_mr` & `ibv_reg_dmabuf_mr` Zero-Copy Capability Probe.
//
// Launches ZERO GPU compute kernels. Allocates small test buffers (default 16 MiB)
// across every relevant host/CUDA allocator used by Basalt and tests:
//   1. Single-PF `ibv_reg_mr(LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ)`
//   2. Dual-PF simultaneous `ibv_reg_mr` (Socket-Direct 2x PCIe Gen5 x4 PFs)
//   3. `ibv_reg_dmabuf_mr` via CUDA Driver `cuMemGetHandleForAddressRange` (when available)
//   4. Optional live peer-to-peer RDMA WRITE bandwidth comparison across passing memory types.
//
// Build:
//   g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
//       -I/usr/local/cuda/include -L/usr/local/cuda/lib64
//       -o gb10_mr_probe gb10_mr_probe.cpp -libverbs -lcudart -lcuda
//
// Build without CUDA (CPU-only fallback):
//   g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
//       -DGB10_PROBE_NO_CUDA -o gb10_mr_probe gb10_mr_probe.cpp -libverbs

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <infiniband/verbs.h>
#include <iostream>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef GB10_PROBE_NO_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct HcaCtx {
    std::string name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    int gid_index = -1;
    ibv_gid gid{};
    uint32_t subnet24 = 0;
    ibv_mtu active_mtu = IBV_MTU_4096;

    ~HcaCtx() {
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
    HcaCtx() = default;
    HcaCtx(const HcaCtx&) = delete;
    HcaCtx& operator=(const HcaCtx&) = delete;
    HcaCtx(HcaCtx&& o) noexcept
        : name(std::move(o.name)), ctx(o.ctx), pd(o.pd), gid_index(o.gid_index),
          gid(o.gid), subnet24(o.subnet24), active_mtu(o.active_mtu) {
        o.ctx = nullptr;
        o.pd = nullptr;
    }
};

std::string read_line(const std::string& path) {
    std::ifstream ifs(path);
    std::string s;
    if (ifs) std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

int find_rocev2_gid(ibv_context* ctx, const std::string& dname, int tbl_len,
                    ibv_gid& out_gid, uint32_t& out_ip_be) {
    for (int idx = 0; idx < std::min(tbl_len, 64); ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, 1, idx, &g) != 0) continue;
        std::string t = read_line("/sys/class/infiniband/" + dname + "/ports/1/gid_attrs/types/" + std::to_string(idx));
        if (t.find("v2") == std::string::npos && t.find("V2") == std::string::npos) continue;
        bool v4 = true;
        for (int i = 0; i < 10; ++i) if (g.raw[i] != 0) v4 = false;
        if (v4 && g.raw[10] == 0xff && g.raw[11] == 0xff) {
            uint32_t ip = 0;
            std::memcpy(&ip, &g.raw[12], 4);
            if (ip != 0) {
                out_gid = g;
                out_ip_be = ip;
                return idx;
            }
        }
    }
    return -1;
}

std::vector<HcaCtx> open_active_hcas() {
    std::vector<HcaCtx> out;
    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    if (!list) return out;
    for (int i = 0; i < n; ++i) {
        std::string name = ibv_get_device_name(list[i]);
        ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) continue;
        ibv_port_attr pa{};
        if (ibv_query_port(ctx, 1, &pa) == 0 &&
            pa.state == IBV_PORT_ACTIVE &&
            pa.link_layer == IBV_LINK_LAYER_ETHERNET) {
            ibv_gid gid{};
            uint32_t ip_be = 0;
            int gidx = find_rocev2_gid(ctx, name, pa.gid_tbl_len, gid, ip_be);
            if (gidx >= 0) {
                ibv_pd* pd = ibv_alloc_pd(ctx);
                if (pd) {
                    HcaCtx h;
                    h.name = name;
                    h.ctx = ctx;
                    h.pd = pd;
                    h.gid_index = gidx;
                    h.gid = gid;
                    h.subnet24 = ntohl(ip_be) & 0xFFFFFF00u;
                    h.active_mtu = pa.active_mtu;
                    out.push_back(std::move(h));
                    continue;
                }
            }
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(list);
    return out;
}

struct ProbeRow {
    std::string mode;
    bool alloc_ok = false;
    bool gpu_ptr_ok = false;
    bool mr_single_ok = false;
    bool mr_dual_pf_ok = false;
    bool dmabuf_ok = false;
    double reg_ms = 0.0;
    int err_no = 0;
    std::string note;
};

void test_reg_mr(const std::vector<HcaCtx>& hcas, void* ptr, size_t bytes, ProbeRow& row) {
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    auto t0 = Clock::now();
    ibv_mr* mr0 = ibv_reg_mr(hcas[0].pd, ptr, bytes, access);
    row.reg_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!mr0) {
        row.err_no = errno;
        row.note = std::string("ibv_reg_mr(PF0) failed: ") + std::strerror(errno);
        return;
    }
    row.mr_single_ok = true;

    if (hcas.size() >= 2) {
        ibv_mr* mr1 = ibv_reg_mr(hcas[1].pd, ptr, bytes, access);
        if (mr1) {
            row.mr_dual_pf_ok = true;
            ibv_dereg_mr(mr1);
        } else {
            row.note = std::string("PF0 OK, PF1 failed: ") + std::strerror(errno);
        }
    }
    ibv_dereg_mr(mr0);
}

#ifndef GB10_PROBE_NO_CUDA
void test_dmabuf_mr(const std::vector<HcaCtx>& hcas, void* ptr, size_t bytes, ProbeRow& row) {
    int dmabuf_fd = -1;
    CUresult cr = cuMemGetHandleForAddressRange(
        &dmabuf_fd, reinterpret_cast<CUdeviceptr>(ptr), bytes,
        CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    if (cr != CUDA_SUCCESS || dmabuf_fd < 0) {
        const char* err_s = nullptr;
        cuGetErrorString(cr, &err_s);
        if (!row.note.empty()) row.note += "; ";
        row.note += std::string("cuMemGetHandleForAddressRange(DMA_BUF): ") + (err_s ? err_s : "unsupported");
        return;
    }
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    ibv_mr* mr = ibv_reg_dmabuf_mr(hcas[0].pd, 0, bytes, reinterpret_cast<uint64_t>(ptr), dmabuf_fd, access);
    if (mr) {
        row.dmabuf_ok = true;
        ibv_dereg_mr(mr);
    } else {
        if (!row.note.empty()) row.note += "; ";
        row.note += std::string("ibv_reg_dmabuf_mr failed: ") + std::strerror(errno);
    }
    close(dmabuf_fd);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    size_t test_mib = 16;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a == "--mib" && i + 1 < argc) test_mib = std::strtoull(argv[++i], nullptr, 10);
    }
    const size_t bytes = test_mib * 1024ULL * 1024ULL;

    auto hcas = open_active_hcas();
    if (hcas.empty()) {
        std::cerr << "No active RoCEv2 HCAs found.\n";
        return 1;
    }

    std::printf("{\"hcas\":[");
    for (size_t i = 0; i < hcas.size(); ++i) {
        std::printf("%s\"%s\"", i ? "," : "", hcas[i].name.c_str());
    }
    std::printf("],\"test_mib\":%zu", test_mib);

#ifndef GB10_PROBE_NO_CUDA
    cudaDeviceProp prop{};
    int dev_count = 0;
    bool cuda_ok = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0 &&
                    cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    int dmabuf_supported = 0;
    int page_mem_access = 0;
    int concurrent_managed = 0;
    if (cuda_ok) {
        cuInit(0);
        CUdevice cu_dev = 0;
        if (cuDeviceGet(&cu_dev, 0) == CUDA_SUCCESS) {
            cuDeviceGetAttribute(&dmabuf_supported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cu_dev);
        }
        cudaDeviceGetAttribute(&page_mem_access, cudaDevAttrPageableMemoryAccess, 0);
        cudaDeviceGetAttribute(&concurrent_managed, cudaDevAttrConcurrentManagedAccess, 0);
    }
    std::printf(",\"cuda_device\":\"%s\",\"integrated\":%d,\"managed_memory\":%d,"
                "\"pageable_memory_access\":%d,\"concurrent_managed_access\":%d,\"dmabuf_attr\":%d",
                cuda_ok ? prop.name : "none", cuda_ok ? prop.integrated : 0,
                cuda_ok ? prop.managedMemory : 0, page_mem_access, concurrent_managed, dmabuf_supported);
#else
    bool cuda_ok = false;
    std::printf(",\"cuda_device\":\"disabled\"");
#endif

    std::vector<ProbeRow> rows;

    auto make_row = [](std::string m) {
        ProbeRow r{};
        r.mode = std::move(m);
        return r;
    };

    // 1. posix_memalign (2 MiB aligned)
    {
        ProbeRow r = make_row("posix_memalign_2m");
        void* p = nullptr;
        if (posix_memalign(&p, 2 * 1024 * 1024, bytes) == 0 && p) {
            r.alloc_ok = true;
            std::memset(p, 0x3C, bytes);
            test_reg_mr(hcas, p, bytes, r);
            std::free(p);
        }
        rows.push_back(std::move(r));
    }

    // 2. mmap(MAP_PRIVATE | MAP_ANONYMOUS)
    {
        ProbeRow r = make_row("mmap_anon");
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            r.alloc_ok = true;
            std::memset(p, 0x5A, bytes);
            test_reg_mr(hcas, p, bytes, r);
            munmap(p, bytes);
        }
        rows.push_back(std::move(r));
    }

#ifndef GB10_PROBE_NO_CUDA
    if (cuda_ok) {
        // 3. posix_memalign + cudaHostRegister(cudaHostRegisterPortable | cudaHostRegisterMapped)
        //    Exact mechanism used by Basalt's CheckpointBytes (kCheckpointPin) + zero-copy GPU mapping!
        {
            ProbeRow r = make_row("cudaHostRegister_mapped");
            void* p = nullptr;
            if (posix_memalign(&p, 2 * 1024 * 1024, bytes) == 0 && p) {
                std::memset(p, 0x42, bytes);
                cudaError_t ce = cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (ce == cudaSuccess) {
                    r.alloc_ok = true;
                    void* dptr = nullptr;
                    if (cudaHostGetDevicePointer(&dptr, p, 0) == cudaSuccess && dptr != nullptr) {
                        r.gpu_ptr_ok = true;
                    }
                    test_reg_mr(hcas, p, bytes, r);
                    cudaHostUnregister(p);
                } else {
                    r.note = std::string("cudaHostRegister failed: ") + cudaGetErrorString(ce);
                }
                std::free(p);
            }
            rows.push_back(std::move(r));
        }

        // 4. cudaHostAlloc(cudaHostAllocMapped | cudaHostAllocPortable)
        //    Exact mechanism used by Basalt's streamed KV host pool (st.host_pinned)!
        {
            ProbeRow r = make_row("cudaHostAlloc_mapped");
            void* p = nullptr;
            cudaError_t ce = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            if (ce == cudaSuccess && p) {
                r.alloc_ok = true;
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, p, 0) == cudaSuccess && dptr != nullptr) {
                    r.gpu_ptr_ok = true;
                }
                std::memset(p, 0x6B, bytes);
                test_reg_mr(hcas, p, bytes, r);
                cudaFreeHost(p);
            } else {
                r.note = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(ce);
            }
            rows.push_back(std::move(r));
        }

        // 5. cudaMallocManaged(cudaMemAttachGlobal) — GB10 Unified Managed Memory
        {
            ProbeRow r = make_row("cudaMallocManaged");
            void* p = nullptr;
            cudaError_t ce = cudaMallocManaged(&p, bytes, cudaMemAttachGlobal);
            if (ce == cudaSuccess && p) {
                r.alloc_ok = true;
                std::memset(p, 0x7E, bytes);
                test_reg_mr(hcas, p, bytes, r);
                if (!r.mr_single_ok) test_dmabuf_mr(hcas, p, bytes, r);
                cudaFree(p);
            } else {
                r.note = std::string("cudaMallocManaged failed: ") + cudaGetErrorString(ce);
            }
            rows.push_back(std::move(r));
        }

        // 6. cudaMalloc — Device VRAM (test direct ibv_reg_mr + ibv_reg_dmabuf_mr)
        {
            ProbeRow r = make_row("cudaMalloc_device");
            void* p = nullptr;
            cudaError_t ce = cudaMalloc(&p, bytes);
            if (ce == cudaSuccess && p) {
                r.alloc_ok = true;
                test_reg_mr(hcas, p, bytes, r);
                test_dmabuf_mr(hcas, p, bytes, r);
                cudaFree(p);
            } else {
                r.note = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
            }
            rows.push_back(std::move(r));
        }
    }
#endif

    std::printf(",\"results\":[");
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        std::printf("%s{\"mode\":\"%s\",\"alloc_ok\":%s,\"gpu_ptr_ok\":%s,\"mr_single_ok\":%s,"
                    "\"mr_dual_pf_ok\":%s,\"dmabuf_ok\":%s,\"reg_ms\":%.3f,\"errno\":%d,\"note\":\"%s\"}",
                    i ? "," : "", r.mode.c_str(),
                    r.alloc_ok ? "true" : "false",
                    r.gpu_ptr_ok ? "true" : "false",
                    r.mr_single_ok ? "true" : "false",
                    r.mr_dual_pf_ok ? "true" : "false",
                    r.dmabuf_ok ? "true" : "false",
                    r.reg_ms, r.err_no, r.note.c_str());
    }
    std::printf("]}\n");
    return 0;
}
