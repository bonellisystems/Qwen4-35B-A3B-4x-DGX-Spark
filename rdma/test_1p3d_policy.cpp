// test_1p3d_policy.cpp — Unit tests for Qwen4-35B-A3B QKVRDMA1 Wire Protocol & 1P3D Router Policy.
// Zero external dependencies.
// Build: g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread -o test_1p3d_policy test_1p3d_policy.cpp

#include "kv_wire_protocol.hpp"
#include "router_1p3d_policy.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void test_exact_qwen4_layout() {
    using namespace qwen4_rdma;
    Qwen4Geometry g{};
    assert(g.n_qsa_layers() == 10);
    assert(g.n_gdn_layers() == 30);
    assert(g.running_head_bytes() == 4108ULL);

    // 32K FP16
    SessionStateLayout l32_fp16{};
    assert(compute_state_layout(32768, kKvFp16, l32_fp16, g, true, false));
    assert(l32_fp16.gdn_per_layer_bytes == 2195456ULL);
    assert(l32_fp16.gdn_total_bytes == 65863680ULL);
    assert(l32_fp16.ple_hist_bytes == 294912ULL);
    assert(l32_fp16.idx_running_total_bytes == 20520ULL);
    assert(l32_fp16.running_state_total_bytes == 66183220ULL);
    assert(l32_fp16.token_ids_bytes == 32768ULL * 4ULL);
    assert(l32_fp16.bytes_per_token_kv == 21760ULL);
    assert(l32_fp16.qsa_all_layers_bytes == 32768ULL * 21760ULL + 5120ULL);
    assert(l32_fp16.total_payload_bytes == 779351092ULL);

    // 32K INT8
    SessionStateLayout l32_i8{};
    assert(compute_state_layout(32768, kKvInt8, l32_i8, g, true, false));
    assert(l32_i8.running_state_total_bytes == 66183220ULL);
    assert(l32_i8.bytes_per_token_kv == 11840ULL);
    assert(l32_i8.k_scale_bytes_per_layer == 32768ULL * 2ULL * 4ULL * 2ULL);
    assert(l32_i8.total_payload_bytes == 454292532ULL);

    // 128K FP16 & INT8
    SessionStateLayout l128_fp16{}, l128_i8{};
    assert(compute_state_layout(131072, kKvFp16, l128_fp16, g, true, false));
    assert(compute_state_layout(131072, kKvInt8, l128_i8, g, true, false));
    assert(l128_fp16.total_payload_bytes == 2918839348ULL);
    assert(l128_i8.total_payload_bytes == 1618605108ULL);

    // 1M FP16 & INT8
    SessionStateLayout l1m_fp16{}, l1m_i8{};
    assert(compute_state_layout(1048576, kKvFp16, l1m_fp16, g, true, false));
    assert(compute_state_layout(1048576, kKvInt8, l1m_i8, g, true, false));
    assert(l1m_fp16.total_payload_bytes == 22887396404ULL);
    assert(l1m_i8.total_payload_bytes == 12485522484ULL);

    // Non-multiple-of-4 n_pos rounds cells up to page_size=4 and pooled_rows = n_pos/4 + 1
    SessionStateLayout l13{};
    assert(compute_state_layout(13, kKvFp16, l13, g, true, false));
    assert(l13.cells == 16ULL);
    assert(l13.pooled_rows == 4ULL);
}

void test_streaming_xxh64_chunk_invariance() {
    using namespace qwen4_rdma;
    std::vector<uint8_t> data(131072 + 19);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    const uint64_t oneshot = xxh64_bytes(data.data(), data.size(), 0x517cc1b727220a95ULL);

    const size_t chunk_sizes[] = {1, 7, 31, 32, 33, 4096, 65536};
    for (size_t cs : chunk_sizes) {
        Xxh64Stream st(0x517cc1b727220a95ULL);
        for (size_t off = 0; off < data.size(); off += cs) {
            st.update(data.data() + off, std::min(cs, data.size() - off));
        }
        assert(st.digest() == oneshot);
    }

    // Flip 1 bit -> digest must change
    data[data.size() / 2] ^= 0x01u;
    assert(xxh64_bytes(data.data(), data.size(), 0x517cc1b727220a95ULL) != oneshot);
}

void test_parallel_merkle_xxh64_invariance_and_tamper() {
    using namespace qwen4_rdma;
    // Empty buffer parity
    ParallelXxh64Stream empty_st(kPayloadHashSeed);
    assert(xxh64_parallel_bytes(nullptr, 0, kPayloadHashSeed) == empty_st.digest());

    // Multi-block buffer spanning > 3 x 4 MiB blocks + odd tail
    const size_t n = 3ULL * kParallelXxhBlockBytes + 123457ULL;
    std::vector<uint8_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = static_cast<uint8_t>((i * 251u + (i >> 12) * 19u + (i >> 22) * 37u + 7u) & 0xFFu);
    }

    const uint64_t par_ref = xxh64_parallel_bytes(buf.data(), buf.size(), kPayloadHashSeed);
    assert(compute_payload_xxh64(buf.data(), buf.size(), kFlagParallelXxh64, kPayloadHashSeed) == par_ref);
    assert(compute_payload_xxh64(buf.data(), buf.size(), 0u, kPayloadHashSeed) ==
           xxh64_bytes(buf.data(), buf.size(), kPayloadHashSeed));

    // Verify 1-thread vs 8-thread pool produce bit-identical digest
    ParallelHashPool pool1(1), pool8(8);
    assert(pool1.hash_all(buf.data(), buf.size(), kPayloadHashSeed) == par_ref);
    assert(pool8.hash_all(buf.data(), buf.size(), kPayloadHashSeed) == par_ref);

    // Streaming ParallelXxh64Stream across arbitrary chunk sizes must match bit-for-bit
    const size_t chunks[] = {97, 65536, kParallelXxhBlockBytes - 13, kParallelXxhBlockBytes,
                             kParallelXxhBlockBytes + 17, 10ULL * 1024ULL * 1024ULL};
    for (size_t cs : chunks) {
        ParallelXxh64Stream st(kPayloadHashSeed);
        for (size_t off = 0; off < buf.size(); off += cs) {
            st.update(buf.data() + off, std::min(cs, buf.size() - off));
        }
        assert(st.digest() == par_ref);
    }

    // 1-bit tamper rejection across first byte, middle block, and final tail byte
    for (size_t pos : {size_t(0), kParallelXxhBlockBytes + 777, n - 1}) {
        buf[pos] ^= 0x01u;
        assert(xxh64_parallel_bytes(buf.data(), buf.size(), kPayloadHashSeed) != par_ref);
        buf[pos] ^= 0x01u;
        assert(xxh64_parallel_bytes(buf.data(), buf.size(), kPayloadHashSeed) == par_ref);
    }

    // Block-order swap sensitivity: swapping block 0 and block 1 MUST change digest
    std::vector<uint8_t> swapped = buf;
    for (size_t i = 0; i < kParallelXxhBlockBytes; ++i) {
        std::swap(swapped[i], swapped[kParallelXxhBlockBytes + i]);
    }
    assert(xxh64_parallel_bytes(swapped.data(), swapped.size(), kPayloadHashSeed) != par_ref);
}

void test_header_validation_and_tamper_rejection() {
    using namespace qwen4_rdma;
    SessionStateLayout lay{};
    assert(compute_state_layout(1024, kKvInt8, lay));
    KvStateHeader hdr{};
    fill_header_from_layout(hdr, lay, 0x123456789abcdef0ULL, 3, 151645,
                            0xfeedfacecafebeefULL, 0x1122334455667788ULL, 0xaabbccddeeff0011ULL);
    std::string err;
    assert(validate_header(hdr, err));

    // Tamper 1 bit in n_pos without recomputing header_xxh64 -> fail-closed
    KvStateHeader bad = hdr;
    bad.n_pos += 4;
    assert(!validate_header(bad, err));
    assert(err.find("header_xxh64") != std::string::npos);

    // Tamper geometry_hash and recompute header_xxh64 -> rejected by geometry check
    KvStateHeader bad_geom = hdr;
    bad_geom.geometry_hash ^= 1ULL;
    bad_geom.header_xxh64 = compute_header_xxh64(bad_geom);
    assert(!validate_header(bad_geom, err));
    assert(err.find("geometry_hash") != std::string::npos);
}

void test_router_1p3d_policy() {
    using namespace qwen4_router_1p3d;
    Router1P3DPolicy pol;

    const char* argv_raw[] = {
        "qwen4_router_cpp",
        "--prefill-backends", "http://127.0.0.1:9001",
        "--decode-backends", "http://127.0.0.1:9002,http://127.0.0.1:9003,http://127.0.0.1:9004",
        "--prefill-threshold-tokens", "8192",
        "--rdma-daemon-map", "0=127.0.0.1:18520:18521,1=127.0.0.1:18522:18523,2=127.0.0.1:18524:18525",
    };
    int argc = static_cast<int>(sizeof(argv_raw) / sizeof(argv_raw[0]));
    std::vector<char*> argv_v;
    for (int i = 0; i < argc; ++i) argv_v.push_back(const_cast<char*>(argv_raw[i]));
    for (int i = 1; i < argc; ++i) {
        assert(pol.parse_cli_arg(argc, argv_v.data(), i));
    }
    assert(pol.enabled());
    assert(pol.config().prefill_backends.size() == 1);
    assert(pol.config().decode_backends.size() == 3);
    assert(pol.config().prefill_threshold_tokens == 8192);
    assert(pol.config().decode_backends[2].rdma_port == 18524);

    // 1) Short prompt (< 8192) stays on unified local DP path
    auto d_short = pol.decide(0x0000000000000005ULL, 2048, 0);
    assert(d_short.mode == RouteMode::kUnifiedDirect);
    assert(d_short.decode_idx == 2);  // 5 % 3 == 2

    // 2) Long prompt (>= 8192) routes to 1P -> 3D RDMA handoff
    auto d_long = pol.decide(0x0000000000000005ULL, 32768, 0);
    assert(d_long.mode == RouteMode::kDisagg1P3D);
    assert(d_long.prefill_idx == 0);
    assert(d_long.decode_idx == 2);
    assert(d_long.session_id != 0);
    std::string p1 = pol.build_phase1_export_json(d_long, 0x5ULL, "fp16");
    assert(p1.find("\"target_rdma_port\":18524") != std::string::npos);
    std::string p2h = Router1P3DPolicy::build_phase2_header(d_long.session_id);
    assert(p2h.rfind("X-Basalt-Rdma-Session: ", 0) == 0);

    // 3) Warm decode prefix hit bypasses 1P handoff even for >= 8192 tokens!
    auto d_warm = pol.decide(0x5ULL, 32768, 0, true);
    assert(d_warm.mode == RouteMode::kUnifiedDirect);
    assert(d_warm.reason == "warm_decode_prefix_hit");

    // 4) >= 2 inflight spillover moves off busy home decode node to least-loaded 3D peer
    pol.mutable_config().decode_backends[2].inflight = 4;
    pol.mutable_config().decode_backends[0].inflight = 1;
    pol.mutable_config().decode_backends[1].inflight = 3;
    auto d_spill = pol.decide(0x5ULL, 16384, 0);
    assert(d_spill.mode == RouteMode::kDisagg1P3D);
    assert(d_spill.decode_idx == 0);

    // 5) Unhealthy 1P backend triggers graceful fail-open to 3D direct
    pol.mutable_config().prefill_backends[0].healthy = false;
    auto d_failopen = pol.decide(0x5ULL, 32768, 0);
    assert(d_failopen.mode == RouteMode::kFailOpenDirect);
    assert(d_failopen.decode_idx == 0);
}

}  // namespace

int main() {
    test_exact_qwen4_layout();
    test_streaming_xxh64_chunk_invariance();
    test_parallel_merkle_xxh64_invariance_and_tamper();
    test_header_validation_and_tamper_rejection();
    test_router_1p3d_policy();
    std::cout << "test_1p3d_policy: ALL PASS\n";
    return 0;
}
