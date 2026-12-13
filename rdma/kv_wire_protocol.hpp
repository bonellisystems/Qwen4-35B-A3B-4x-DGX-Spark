// kv_wire_protocol.hpp — Exact Byte-Accurate Basalt Qwen4-35B-A3B Hybrid KV+GDN
// Wire Container & Parallel Checksum Library for 1P+3D ConnectX-7 RDMA Disaggregation.
//
// Matches Basalt's live QfnSession / ConversationKv / RunningState layout byte-for-byte:
//   - src/models/qwen4exp/serve/qfn_slots.cpp      (QfnEngine::slot_running_state, slot_save_cells, slot_direct_state_desc)
//   - src/models/qwen4exp/conversation/conversation_state.cpp   (GDN + PLE + QSA indexer running state)
//   - src/models/qwen4exp/conversation/conversation_snapshot.cpp (QSA KV + scales + idx_pooled)
//   - include/basalt/models/qwen4exp/shape.hpp     (kA3b: embd=2048, heads=16, gdn_v=32, idx_dim=128)
//
// Zero external dependencies (C++20 stdlib only). Safe to include in both standalone
// RDMA daemons and Basalt's --serve runtime.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace qwen4_rdma {

inline constexpr char kWireMagic[8] = {'Q', 'K', 'V', 'R', 'D', 'M', 'A', '1'};
inline constexpr uint32_t kWireVersion = 1;

// Exact ConversationKv::format values from Basalt conversation_snapshot.cpp
enum KvDtype : uint32_t {
    kKvFp16 = 0,       // K, V in FP16 (20,480 B/tok + 1,280 B/tok idx_pooled across 10 QSA layers)
    kKvInt8 = 1,       // K_q, V_q in INT8 + FP16 scales per 64 (10,560 + 1,280 B/tok)
    kKvQ4_0 = 2,       // Rotated Q4_0 (18 B/32 elems -> 144 B/head/cell)
    kKvK8V4 = 3,       // Hybrid K=INT8 + K_scale, V=Q4_0
    kKvNvFp4 = 4,      // Rotated NVFP4 (144 B/head/cell)
    kKvK8V5 = 5,       // Rotated K=Q8_0 (34 B/32), V=Q5_1 (24 B/32)
    kKvInt8Rot = 17,   // Rotated INT8 (format 1 + 16)
};

enum HeaderFlags : uint32_t {
    kFlagNone = 0,
    kFlagHasPleHist = 1u << 0,
    kFlagHasDraftKv = 1u << 1,
    kFlagCvecOn = 1u << 2,
    kFlagBenchmarkWrap = 1u << 3,   // Bounded-slab streaming benchmark (payload wrapped across slab)
    kFlagParallelXxh64 = 1u << 4,   // Deterministic 4 MiB block-Merkle parallel XXH64 payload digest
};

// Exact Qwen4-35B-A3B (kA3b) ModelGeometry matching Basalt shape.hpp + qsa_real_shapes()
struct Qwen4Geometry {
    int64_t n_embd = 2048;
    int64_t n_layers = 40;
    int64_t qsa_interval = 4;        // layers 3,7,11,15,19,23,27,31,35,39 -> 10 QSA, 30 GDN
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 32;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 8192; // 2*128*16 + 128*32
    int64_t ssm_value_dim = 4096;     // 128*32
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;
    int64_t idx_block = 4;
    int64_t page_size = 4;
    int64_t hc = 4;
    int64_t hc_lr = 256;
    int64_t n_expert = 256;
    int64_t n_ff = 512;
    int64_t ng_hist = 9;              // (PLE_CONV_KERNEL - 1) * NGRAM_SIZE = 3 * 3
    int64_t vis_max_images = 256;     // QfnEngine::kVisMaxImages
    int64_t kv_q8_group = 64;         // basalt::kernels::KV_Q8_GROUP

    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    constexpr int64_t ple_hc_dim() const { return hc * n_embd; }
    // 2*int32 (ple_prev) + 1*int32 (n_imgs) + 256 * sizeof(VisImg{4*int32}) = 12 + 4096 = 4108 B
    constexpr uint64_t running_head_bytes() const {
        return 3ULL * sizeof(int32_t) + static_cast<uint64_t>(vis_max_images) * 4ULL * sizeof(int32_t);
    }
};

// ============================================================================
// Canonical Streaming XXH64 (100% chunk-size independent, prefetched 4x unroll)
// Produces bit-identical 64-bit digests whether fed 1 byte, 16 MiB Basalt
// ConversationBuffer segments, 64 MiB TCP reads, or 3 GiB direct-SHM slabs.
// ============================================================================
inline constexpr uint64_t kXxhP1 = 11400714785074694791ULL;
inline constexpr uint64_t kXxhP2 = 14029467366897019727ULL;
inline constexpr uint64_t kXxhP3 = 1609587929392839161ULL;
inline constexpr uint64_t kXxhP4 = 9650029242287828579ULL;
inline constexpr uint64_t kXxhP5 = 2870177450012600261ULL;

inline constexpr size_t kParallelXxhBlockBytes = 4ULL * 1024ULL * 1024ULL;  // 4 MiB fixed Merkle leaf block
inline constexpr uint64_t kPayloadHashSeed = 0x517cc1b727220a95ULL;
inline constexpr uint64_t kParallelXxhBlockSalt = 0x9e3779b97f4a7c15ULL;
inline constexpr uint64_t kParallelXxhRootSalt = 0x5041525858483634ULL;     // "PARXXH64"

inline uint64_t rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

class Xxh64Stream {
public:
    explicit Xxh64Stream(uint64_t seed = 0) { reset(seed); }

    void reset(uint64_t seed = 0) {
        seed_ = seed;
        total_len_ = 0;
        mem_size_ = 0;
        v1_ = seed + kXxhP1 + kXxhP2;
        v2_ = seed + kXxhP2;
        v3_ = seed;
        v4_ = seed - kXxhP1;
    }

    void update(const void* data, size_t len) {
        if (len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + len;
        total_len_ += static_cast<uint64_t>(len);

        if (mem_size_ + len < 32) {
            std::memcpy(mem_ + mem_size_, p, len);
            mem_size_ += len;
            return;
        }
        if (mem_size_ > 0) {
            size_t fill = 32 - mem_size_;
            std::memcpy(mem_ + mem_size_, p, fill);
            process_stripe(mem_);
            p += fill;
            mem_size_ = 0;
        }
        while (p + 128 <= end) {
#if defined(__GNUC__) || defined(__clang__)
            if (static_cast<size_t>(end - p) >= 640) __builtin_prefetch(p + 512, 0, 0);
#endif
            process_stripe(p);
            process_stripe(p + 32);
            process_stripe(p + 64);
            process_stripe(p + 96);
            p += 128;
        }
        while (p + 32 <= end) {
            process_stripe(p);
            p += 32;
        }
        if (p < end) {
            mem_size_ = static_cast<size_t>(end - p);
            std::memcpy(mem_, p, mem_size_);
        }
    }

    uint64_t digest() const {
        uint64_t h = 0;
        if (total_len_ >= 32) {
            h = rotl64(v1_, 1) + rotl64(v2_, 7) + rotl64(v3_, 12) + rotl64(v4_, 18);
            h = merge_round(h, v1_);
            h = merge_round(h, v2_);
            h = merge_round(h, v3_);
            h = merge_round(h, v4_);
        } else {
            h = seed_ + kXxhP5;
        }
        h += total_len_;

        const uint8_t* p = mem_;
        const uint8_t* const end = mem_ + mem_size_;
        while (p + 8 <= end) {
            uint64_t k1 = round(0, load64(p));
            h ^= k1;
            h = rotl64(h, 27) * kXxhP1 + kXxhP4;
            p += 8;
        }
        if (p + 4 <= end) {
            uint32_t w = 0;
            std::memcpy(&w, p, 4);
            h ^= static_cast<uint64_t>(w) * kXxhP1;
            h = rotl64(h, 23) * kXxhP2 + kXxhP3;
            p += 4;
        }
        while (p < end) {
            h ^= static_cast<uint64_t>(*p) * kXxhP5;
            h = rotl64(h, 11) * kXxhP1;
            ++p;
        }
        h ^= h >> 33;
        h *= kXxhP2;
        h ^= h >> 29;
        h *= kXxhP3;
        h ^= h >> 32;
        return h;
    }

private:
    static uint64_t load64(const uint8_t* p) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        return v;
    }
    static uint64_t round(uint64_t acc, uint64_t in) {
        acc += in * kXxhP2;
        acc = rotl64(acc, 31);
        acc *= kXxhP1;
        return acc;
    }
    static uint64_t merge_round(uint64_t acc, uint64_t val) {
        val = round(0, val);
        acc ^= val;
        acc = acc * kXxhP1 + kXxhP4;
        return acc;
    }
    void process_stripe(const uint8_t* p) {
        v1_ = round(v1_, load64(p + 0));
        v2_ = round(v2_, load64(p + 8));
        v3_ = round(v3_, load64(p + 16));
        v4_ = round(v4_, load64(p + 24));
    }

    uint64_t seed_ = 0;
    uint64_t total_len_ = 0;
    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0;
    uint8_t mem_[32] = {};
    size_t mem_size_ = 0;
};

inline uint64_t xxh64_bytes(const void* data, size_t bytes, uint64_t seed = 0) {
    Xxh64Stream st(seed);
    st.update(data, bytes);
    return st.digest();
}

// ============================================================================
// Deterministic Parallel Block-Merkle XXH64 (4 MiB Fixed Leaves + Fold Root)
//
// Properties:
//   - 100% deterministic & thread-count / chunk-size independent (bit-identical
//     across 1-thread streaming, N-thread parallel, and wave-pipelined RDMA).
//   - Full fail-closed 1-bit tamper sensitivity across EVERY byte, block order,
//     and total byte length.
//   - Persistent zero-spawn worker pool with dynamic atomic block claiming for
//     heterogeneous Arm64 P/E-core balance (10x Cortex-X925 + 10x Cortex-A725).
// ============================================================================
inline size_t parallel_xxh64_block_count(size_t total_bytes) {
    return (total_bytes + kParallelXxhBlockBytes - 1ULL) / kParallelXxhBlockBytes;
}

inline uint64_t parallel_xxh64_block_seed(size_t block_idx, uint64_t seed = kPayloadHashSeed) {
    return seed ^ ((static_cast<uint64_t>(block_idx) + 1ULL) * kParallelXxhBlockSalt);
}

inline uint64_t parallel_xxh64_leaf(const uint8_t* base, size_t total_bytes, size_t block_idx,
                                    uint64_t seed = kPayloadHashSeed) {
    const size_t off = block_idx * kParallelXxhBlockBytes;
    const size_t len = std::min<size_t>(kParallelXxhBlockBytes, total_bytes - off);
    return xxh64_bytes(base + off, len, parallel_xxh64_block_seed(block_idx, seed));
}

inline uint64_t parallel_xxh64_finalize(const uint64_t* leaves, size_t n_blocks,
                                        uint64_t total_bytes, uint64_t seed = kPayloadHashSeed) {
    Xxh64Stream root(seed ^ kParallelXxhRootSalt);
    const uint64_t meta[2] = {total_bytes, static_cast<uint64_t>(kParallelXxhBlockBytes)};
    root.update(meta, sizeof(meta));
    if (n_blocks > 0 && leaves != nullptr) {
        root.update(leaves, n_blocks * sizeof(uint64_t));
    }
    return root.digest();
}

inline unsigned default_parallel_hash_threads() {
    if (const char* env = std::getenv("QWEN4_RDMA_HASH_THREADS"); env && *env) {
        int v = std::atoi(env);
        if (v >= 1 && v <= 64) return static_cast<unsigned>(v);
    }
    const unsigned hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    return std::clamp<unsigned>(hw >= 16u ? 10u : (hw / 2u), 1u, 10u);
}

class ParallelHashPool {
public:
    explicit ParallelHashPool(unsigned n_threads = 0) {
        const unsigned total = (n_threads > 0) ? n_threads : default_parallel_hash_threads();
        total_threads_ = std::max<unsigned>(1u, total);
        const unsigned helpers = total_threads_ - 1u;
        workers_.reserve(helpers);
        for (unsigned i = 0; i < helpers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ParallelHashPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    ParallelHashPool(const ParallelHashPool&) = delete;
    ParallelHashPool& operator=(const ParallelHashPool&) = delete;

    unsigned thread_count() const { return total_threads_; }

    // Hash blocks [blk_lo, blk_hi) of payload [base, base + total_bytes) into leaves[blk_lo..blk_hi-1].
    void hash_blocks(const void* payload, size_t total_bytes, size_t blk_lo, size_t blk_hi,
                     uint64_t* leaves, uint64_t seed = kPayloadHashSeed) {
        if (blk_lo >= blk_hi || leaves == nullptr) return;
        const auto* base = static_cast<const uint8_t*>(payload);
        const size_t count = blk_hi - blk_lo;
        if (count <= 1 || workers_.empty()) {
            for (size_t b = blk_lo; b < blk_hi; ++b) {
                leaves[b] = parallel_xxh64_leaf(base, total_bytes, b, seed);
            }
            return;
        }

        std::lock_guard<std::mutex> jlk(job_mu_);
        const size_t active_helpers = std::min<size_t>(workers_.size(), count - 1);
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_base_ = base;
            job_total_bytes_ = total_bytes;
            job_hi_ = blk_hi;
            job_leaves_ = leaves;
            job_seed_ = seed;
            next_blk_.store(blk_lo, std::memory_order_relaxed);
            active_helpers_ = workers_.size();
            done_helpers_.store(0, std::memory_order_relaxed);
            (void)active_helpers;
            ++gen_;
        }
        cv_.notify_all();

        // Calling thread participates in dynamic work stealing alongside pool helpers
        run_job_slice();

        // Wait for all helpers to complete their final claimed block
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&]() {
            return done_helpers_.load(std::memory_order_acquire) >= active_helpers_;
        });
    }

    uint64_t hash_all(const void* payload, size_t total_bytes, uint64_t seed = kPayloadHashSeed) {
        const size_t n_blocks = parallel_xxh64_block_count(total_bytes);
        if (n_blocks == 0) {
            return parallel_xxh64_finalize(nullptr, 0, 0, seed);
        }
        std::vector<uint64_t> leaves(n_blocks, 0);
        hash_blocks(payload, total_bytes, 0, n_blocks, leaves.data(), seed);
        return parallel_xxh64_finalize(leaves.data(), n_blocks, total_bytes, seed);
    }

private:
    void run_job_slice() {
        const uint8_t* base = job_base_;
        const size_t total_bytes = job_total_bytes_;
        const size_t hi = job_hi_;
        uint64_t* leaves = job_leaves_;
        const uint64_t seed = job_seed_;
        while (true) {
            const size_t b = next_blk_.fetch_add(1, std::memory_order_relaxed);
            if (b >= hi) break;
            leaves[b] = parallel_xxh64_leaf(base, total_bytes, b, seed);
        }
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            run_job_slice();
            if (done_helpers_.fetch_add(1, std::memory_order_acq_rel) + 1 >= active_helpers_) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    unsigned total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex job_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const uint8_t* job_base_ = nullptr;
    size_t job_total_bytes_ = 0;
    size_t job_hi_ = 0;
    uint64_t* job_leaves_ = nullptr;
    uint64_t job_seed_ = 0;
    size_t active_helpers_ = 0;
    std::atomic<size_t> next_blk_{0};
    std::atomic<size_t> done_helpers_{0};
};

inline ParallelHashPool& global_hash_pool() {
    static ParallelHashPool pool;
    return pool;
}

inline uint64_t xxh64_parallel_bytes(const void* data, size_t bytes, uint64_t seed = kPayloadHashSeed) {
    return global_hash_pool().hash_all(data, bytes, seed);
}

// Streaming chunk-size-independent twin of xxh64_parallel_bytes() (bit-identical digest).
class ParallelXxh64Stream {
public:
    explicit ParallelXxh64Stream(uint64_t seed = kPayloadHashSeed) { reset(seed); }

    void reset(uint64_t seed = kPayloadHashSeed) {
        seed_ = seed;
        total_bytes_ = 0;
        cur_block_idx_ = 0;
        cur_filled_ = 0;
        leaves_.clear();
        cur_hasher_.reset(parallel_xxh64_block_seed(0, seed_));
    }

    void update(const void* data, size_t len) {
        if (len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        size_t rem = len;
        total_bytes_ += static_cast<uint64_t>(len);
        while (rem > 0) {
            const size_t space = kParallelXxhBlockBytes - cur_filled_;
            const size_t take = std::min<size_t>(rem, space);
            cur_hasher_.update(p, take);
            p += take;
            rem -= take;
            cur_filled_ += take;
            if (cur_filled_ == kParallelXxhBlockBytes) {
                leaves_.push_back(cur_hasher_.digest());
                ++cur_block_idx_;
                cur_filled_ = 0;
                cur_hasher_.reset(parallel_xxh64_block_seed(cur_block_idx_, seed_));
            }
        }
    }

    uint64_t digest() const {
        if (cur_filled_ == 0) {
            return parallel_xxh64_finalize(leaves_.data(), leaves_.size(), total_bytes_, seed_);
        }
        std::vector<uint64_t> all = leaves_;
        all.push_back(cur_hasher_.digest());
        return parallel_xxh64_finalize(all.data(), all.size(), total_bytes_, seed_);
    }

private:
    uint64_t seed_ = kPayloadHashSeed;
    uint64_t total_bytes_ = 0;
    size_t cur_block_idx_ = 0;
    size_t cur_filled_ = 0;
    std::vector<uint64_t> leaves_;
    Xxh64Stream cur_hasher_;
};

inline uint64_t compute_payload_xxh64(const void* data, size_t bytes, uint32_t header_flags,
                                      uint64_t seed = kPayloadHashSeed) {
    if ((header_flags & kFlagParallelXxh64) != 0) {
        return xxh64_parallel_bytes(data, bytes, seed);
    }
    return xxh64_bytes(data, bytes, seed);
}

inline uint64_t geometry_hash64(const Qwen4Geometry& g) {
    const std::array<int64_t, 18> key = {
        g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
        g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
        g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
        g.hc, g.hc_lr, g.n_expert, g.n_ff};
    return xxh64_bytes(key.data(), key.size() * sizeof(int64_t), 0x424153414c5434ULL);
}

// ============================================================================
// Exact Byte Layout Calculator for Qwen4-35B-A3B Live Basalt Session State
// ============================================================================
struct SessionStateLayout {
    uint64_t n_pos = 0;
    uint64_t cells = 0;            // rounded up to page_size=4
    uint64_t pooled_rows = 0;      // n_pos > 0 ? n_pos/4 + 1 : 0
    uint32_t kv_dtype = kKvFp16;
    uint32_t n_qsa_layers = 0;
    uint32_t n_gdn_layers = 0;
    bool has_ple_hist = true;
    bool has_draft_kv = false;

    // Constant-size running state (independent of L)
    uint64_t running_head_bytes = 0;    // 4,108 B (ple_prev[2] + n_imgs + VisImg[256])
    uint64_t gdn_per_layer_bytes = 0;   // 2,195,456 B = (128*32*128 + 8192*3)*4
    uint64_t gdn_total_bytes = 0;       // 65,863,680 B (30 layers)
    uint64_t ple_hist_bytes = 0;        // 294,912 B = 9 * 8192 * 4
    uint64_t idx_tail_per_layer = 0;    // 1,536 B = 3 * 128 * 4
    uint64_t idx_dead_per_layer = 0;    // 512 B = 128 * 4
    uint64_t idx_block_pos_per_layer = 0; // 4 B = sizeof(int32_t)
    uint64_t idx_running_total_bytes = 0; // 20,520 B (10 layers)
    uint64_t running_state_total_bytes = 0; // 66,183,220 B exact for Qwen4-35B-A3B

    // Token history
    uint64_t token_ids_bytes = 0;       // n_pos * 4 B

    // Per-QSA-layer KV + Indexer pooled keys
    uint64_t k_bytes_per_layer = 0;
    uint64_t v_bytes_per_layer = 0;
    uint64_t k_scale_bytes_per_layer = 0;
    uint64_t v_scale_bytes_per_layer = 0;
    uint64_t pooled_bytes_per_layer = 0;
    uint64_t qsa_layer_total_bytes = 0; // k + v + k_scale + v_scale + pooled
    uint64_t qsa_all_layers_bytes = 0;  // 10 * qsa_layer_total_bytes
    uint64_t draft_kv_bytes = 0;        // optional MTP draft layer (include_index = false)

    // Grand totals
    uint64_t total_payload_bytes = 0;   // running_state + token_ids + qsa_all_layers + draft_kv
    uint64_t bytes_per_token_kv = 0;    // marginal KV+idx bytes/token across all QSA layers
};

inline bool kv_dtype_bytes_per_head(uint32_t kv_dtype, int64_t head_dim,
                                    uint64_t& k_bph, uint64_t& v_bph,
                                    uint64_t& ks_bph, uint64_t& vs_bph,
                                    int64_t kv_q8_group = 64) {
    const uint32_t base = (kv_dtype >= 16) ? (kv_dtype - 16) : kv_dtype;
    k_bph = v_bph = ks_bph = vs_bph = 0;
    switch (base) {
        case kKvFp16:
            k_bph = static_cast<uint64_t>(head_dim) * 2ULL;
            v_bph = static_cast<uint64_t>(head_dim) * 2ULL;
            return true;
        case kKvInt8:
            if (head_dim % kv_q8_group != 0) return false;
            k_bph = static_cast<uint64_t>(head_dim);
            v_bph = static_cast<uint64_t>(head_dim);
            ks_bph = static_cast<uint64_t>(head_dim / kv_q8_group) * 2ULL;
            vs_bph = ks_bph;
            return true;
        case kKvQ4_0:
        case kKvNvFp4:
            if (head_dim % 32 != 0) return false;
            k_bph = static_cast<uint64_t>(head_dim / 32) * 18ULL;
            v_bph = k_bph;
            return true;
        case kKvK8V4:
            if (head_dim % kv_q8_group != 0 || head_dim % 32 != 0) return false;
            k_bph = static_cast<uint64_t>(head_dim);
            ks_bph = static_cast<uint64_t>(head_dim / kv_q8_group) * 2ULL;
            v_bph = static_cast<uint64_t>(head_dim / 32) * 18ULL;
            return true;
        case kKvK8V5:
            if (head_dim % 32 != 0) return false;
            k_bph = static_cast<uint64_t>(head_dim / 32) * 34ULL;
            v_bph = static_cast<uint64_t>(head_dim / 32) * 24ULL;
            return true;
        default:
            return false;
    }
}

inline const char* kv_dtype_name(uint32_t kv_dtype) {
    switch (kv_dtype) {
        case kKvFp16: return "fp16";
        case kKvInt8: return "int8";
        case kKvInt8Rot: return "int8_rot";
        case kKvQ4_0: return "q4_0";
        case kKvK8V4: return "k8v4";
        case kKvNvFp4: return "nvfp4";
        case kKvK8V5: return "k8v5";
        default: return "unknown";
    }
}

inline bool parse_kv_dtype(const std::string& name, uint32_t& out) {
    if (name == "fp16") { out = kKvFp16; return true; }
    if (name == "int8") { out = kKvInt8; return true; }
    if (name == "int8_rot") { out = kKvInt8Rot; return true; }
    if (name == "q4_0") { out = kKvQ4_0; return true; }
    if (name == "k8v4") { out = kKvK8V4; return true; }
    if (name == "nvfp4") { out = kKvNvFp4; return true; }
    if (name == "k8v5") { out = kKvK8V5; return true; }
    return false;
}

inline bool compute_state_layout(uint64_t n_pos, uint32_t kv_dtype, SessionStateLayout& out,
                                 const Qwen4Geometry& g = Qwen4Geometry{},
                                 bool has_ple_hist = true, bool has_draft_kv = false) {
    uint64_t k_bph = 0, v_bph = 0, ks_bph = 0, vs_bph = 0;
    if (!kv_dtype_bytes_per_head(kv_dtype, g.head_dim, k_bph, v_bph, ks_bph, vs_bph, g.kv_q8_group)) {
        return false;
    }
    out = SessionStateLayout{};
    out.n_pos = n_pos;
    out.cells = (n_pos == 0) ? 0ULL : ((n_pos + static_cast<uint64_t>(g.page_size) - 1ULL) /
                                       static_cast<uint64_t>(g.page_size)) *
                                          static_cast<uint64_t>(g.page_size);
    out.pooled_rows = (n_pos > 0) ? (n_pos / static_cast<uint64_t>(g.idx_block) + 1ULL) : 0ULL;
    out.kv_dtype = kv_dtype;
    out.n_qsa_layers = static_cast<uint32_t>(g.n_qsa_layers());
    out.n_gdn_layers = static_cast<uint32_t>(g.n_gdn_layers());
    out.has_ple_hist = has_ple_hist;
    out.has_draft_kv = has_draft_kv;

    // Fixed running state (exact match to QfnEngine::running_bytes)
    out.running_head_bytes = g.running_head_bytes();
    const uint64_t gdn_rec_floats = static_cast<uint64_t>(g.ssm_state_size) *
                                    static_cast<uint64_t>(g.ssm_v_heads) *
                                    static_cast<uint64_t>(g.ssm_state_size);
    const uint64_t gdn_conv_floats = static_cast<uint64_t>(g.ssm_conv_channels) *
                                     static_cast<uint64_t>(g.ssm_d_conv - 1);
    out.gdn_per_layer_bytes = (gdn_rec_floats + gdn_conv_floats) * sizeof(float);
    out.gdn_total_bytes = static_cast<uint64_t>(out.n_gdn_layers) * out.gdn_per_layer_bytes;
    out.ple_hist_bytes = has_ple_hist
                             ? static_cast<uint64_t>(g.ng_hist) * static_cast<uint64_t>(g.ple_hc_dim()) * sizeof(float)
                             : 0ULL;
    out.idx_tail_per_layer = static_cast<uint64_t>(g.idx_block - 1) * static_cast<uint64_t>(g.idx_key_dim) * sizeof(float);
    out.idx_dead_per_layer = static_cast<uint64_t>(g.idx_key_dim) * sizeof(float);
    out.idx_block_pos_per_layer = sizeof(int32_t);
    out.idx_running_total_bytes = static_cast<uint64_t>(out.n_qsa_layers) *
                                  (out.idx_tail_per_layer + out.idx_dead_per_layer + out.idx_block_pos_per_layer);
    out.running_state_total_bytes = out.running_head_bytes + out.gdn_total_bytes +
                                    out.ple_hist_bytes + out.idx_running_total_bytes;

    // Token history
    out.token_ids_bytes = n_pos * sizeof(int32_t);

    // QSA KV + pooled indexer keys
    const uint64_t nh = static_cast<uint64_t>(g.n_head_kv);
    out.k_bytes_per_layer = out.cells * nh * k_bph;
    out.v_bytes_per_layer = out.cells * nh * v_bph;
    out.k_scale_bytes_per_layer = out.cells * nh * ks_bph;
    out.v_scale_bytes_per_layer = out.cells * nh * vs_bph;
    out.pooled_bytes_per_layer = out.pooled_rows * static_cast<uint64_t>(g.idx_key_dim) * sizeof(float);
    out.qsa_layer_total_bytes = out.k_bytes_per_layer + out.v_bytes_per_layer +
                                out.k_scale_bytes_per_layer + out.v_scale_bytes_per_layer +
                                out.pooled_bytes_per_layer;
    out.qsa_all_layers_bytes = static_cast<uint64_t>(out.n_qsa_layers) * out.qsa_layer_total_bytes;

    // Optional MTP draft KV (include_index = false -> no pooled indexer keys)
    out.draft_kv_bytes = has_draft_kv
                             ? (out.k_bytes_per_layer + out.v_bytes_per_layer +
                                out.k_scale_bytes_per_layer + out.v_scale_bytes_per_layer)
                             : 0ULL;

    out.total_payload_bytes = out.running_state_total_bytes + out.token_ids_bytes +
                              out.qsa_all_layers_bytes + out.draft_kv_bytes;

    // Marginal per-token KV + indexer growth across all QSA layers
    const uint64_t kv_per_tok_layer = nh * (k_bph + v_bph + ks_bph + vs_bph);
    const uint64_t idx_per_tok_layer = (static_cast<uint64_t>(g.idx_key_dim) * sizeof(float)) /
                                       static_cast<uint64_t>(g.idx_block);
    out.bytes_per_token_kv = static_cast<uint64_t>(out.n_qsa_layers) * (kv_per_tok_layer + idx_per_tok_layer);
    return true;
}

// ============================================================================
// Fixed 256-Byte Little-Endian Wire Header (QKVRDMA1)
// Placed at byte 0 of both SHM/file exports and RDMA control handshake!
// ============================================================================
#pragma pack(push, 1)
struct KvStateHeader {
    char magic[8];               // "QKVRDMA1"
    uint32_t version;            // kWireVersion = 1
    uint32_t flags;              // HeaderFlags bitmask
    uint64_t session_id;         // 64-bit unique session transfer ID
    uint64_t n_pos;              // Live token count L (0..max_context)
    uint32_t kv_dtype;           // KvDtype (matches ConversationKv::format)
    int32_t slot_id;             // Source/hint slot ID on Prefill node
    int32_t last_token;          // Last token ID (also next decode anchor)
    uint32_t n_qsa_layers;       // 10 for Qwen4-35B-A3B
    uint32_t n_gdn_layers;       // 30 for Qwen4-35B-A3B
    uint32_t page_size;          // 4
    uint64_t model_sha;          // 64-bit model pack identity hash
    uint64_t geometry_hash;      // 64-bit ModelGeometry contract hash
    uint64_t prefix_hash;        // 64-bit hash of token_ids[0..n_pos)
    uint64_t cells;              // Page-rounded cell count
    uint64_t pooled_rows;        // n_pos > 0 ? n_pos/4 + 1 : 0
    uint64_t running_state_bytes;// 66,183,220 B exact for Qwen4-35B-A3B
    uint64_t token_ids_bytes;    // n_pos * 4 B
    uint64_t k_bytes_per_layer;
    uint64_t v_bytes_per_layer;
    uint64_t k_scale_bytes_per_layer;
    uint64_t v_scale_bytes_per_layer;
    uint64_t pooled_bytes_per_layer;
    uint64_t draft_kv_bytes;
    uint64_t total_payload_bytes;
    uint64_t payload_xxh64;      // 64-bit order-sensitive checksum over payload bytes
    uint64_t reserved[9];        // Zero-filled for forward compatibility (pads header to 256 B)
    uint64_t header_xxh64;       // Checksum over bytes [0, offsetof(header_xxh64))
};
#pragma pack(pop)

static_assert(sizeof(KvStateHeader) == 256, "KvStateHeader must be exactly 256 bytes");

inline uint64_t compute_header_xxh64(const KvStateHeader& h) {
    return xxh64_bytes(&h, offsetof(KvStateHeader, header_xxh64), 0x514b5648445231ULL);
}

inline void fill_header_from_layout(KvStateHeader& h, const SessionStateLayout& lay,
                                    uint64_t session_id, int32_t slot_id, int32_t last_token,
                                    uint64_t model_sha, uint64_t prefix_hash,
                                    uint64_t payload_xxh64, uint32_t extra_flags = kFlagParallelXxh64,
                                    const Qwen4Geometry& g = Qwen4Geometry{}) {
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kWireMagic, 8);
    h.version = kWireVersion;
    h.flags = extra_flags | (lay.has_ple_hist ? kFlagHasPleHist : 0u) |
              (lay.has_draft_kv ? kFlagHasDraftKv : 0u);
    h.session_id = session_id;
    h.n_pos = lay.n_pos;
    h.kv_dtype = lay.kv_dtype;
    h.slot_id = slot_id;
    h.last_token = last_token;
    h.n_qsa_layers = lay.n_qsa_layers;
    h.n_gdn_layers = lay.n_gdn_layers;
    h.page_size = static_cast<uint32_t>(g.page_size);
    h.model_sha = model_sha;
    h.geometry_hash = geometry_hash64(g);
    h.prefix_hash = prefix_hash;
    h.cells = lay.cells;
    h.pooled_rows = lay.pooled_rows;
    h.running_state_bytes = lay.running_state_total_bytes;
    h.token_ids_bytes = lay.token_ids_bytes;
    h.k_bytes_per_layer = lay.k_bytes_per_layer;
    h.v_bytes_per_layer = lay.v_bytes_per_layer;
    h.k_scale_bytes_per_layer = lay.k_scale_bytes_per_layer;
    h.v_scale_bytes_per_layer = lay.v_scale_bytes_per_layer;
    h.pooled_bytes_per_layer = lay.pooled_bytes_per_layer;
    h.draft_kv_bytes = lay.draft_kv_bytes;
    h.total_payload_bytes = lay.total_payload_bytes;
    h.payload_xxh64 = payload_xxh64;
    h.header_xxh64 = compute_header_xxh64(h);
}

inline bool validate_header(const KvStateHeader& h, std::string& err,
                            const Qwen4Geometry& expected_g = Qwen4Geometry{},
                            uint64_t expected_model_sha = 0) {
    if (std::memcmp(h.magic, kWireMagic, 8) != 0) {
        err = "bad wire magic (expected QKVRDMA1)";
        return false;
    }
    if (h.version != kWireVersion) {
        err = "unsupported wire version " + std::to_string(h.version);
        return false;
    }
    if (compute_header_xxh64(h) != h.header_xxh64) {
        err = "header_xxh64 checksum mismatch";
        return false;
    }
    if (h.geometry_hash != geometry_hash64(expected_g)) {
        err = "geometry_hash mismatch (incompatible model shape)";
        return false;
    }
    if (expected_model_sha != 0 && h.model_sha != expected_model_sha) {
        err = "model_sha mismatch";
        return false;
    }
    SessionStateLayout lay{};
    const bool has_ple = (h.flags & kFlagHasPleHist) != 0;
    const bool has_draft = (h.flags & kFlagHasDraftKv) != 0;
    if (!compute_state_layout(h.n_pos, h.kv_dtype, lay, expected_g, has_ple, has_draft)) {
        err = "unsupported kv_dtype=" + std::to_string(h.kv_dtype);
        return false;
    }
    if (h.cells != lay.cells || h.pooled_rows != lay.pooled_rows ||
        h.n_qsa_layers != lay.n_qsa_layers || h.n_gdn_layers != lay.n_gdn_layers ||
        h.running_state_bytes != lay.running_state_total_bytes ||
        h.token_ids_bytes != lay.token_ids_bytes ||
        h.k_bytes_per_layer != lay.k_bytes_per_layer ||
        h.v_bytes_per_layer != lay.v_bytes_per_layer ||
        h.k_scale_bytes_per_layer != lay.k_scale_bytes_per_layer ||
        h.v_scale_bytes_per_layer != lay.v_scale_bytes_per_layer ||
        h.pooled_bytes_per_layer != lay.pooled_bytes_per_layer ||
        h.draft_kv_bytes != lay.draft_kv_bytes ||
        h.total_payload_bytes != lay.total_payload_bytes) {
        err = "tensor byte sizes do not match Qwen4-35B-A3B layout for n_pos/kv_dtype";
        return false;
    }
    return true;
}

}  // namespace qwen4_rdma
