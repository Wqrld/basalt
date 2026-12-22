// src/models/mistral5/kernels/batch_bench.hpp - --batch-bench: a batch window's products at 4..96 rows on the decode kernels
// and on the prompt path's tensor-core kernels, on synthetic weights of the model's shapes (times only).
#pragma once

#include "kernel_test.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5::batch_bench_detail {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
using kernel_test::Rng;

inline void run_batch_bench() {
    constexpr int NE = 512, K = 10, LT = 768, F = 4096, E = 3072, R = 96, P = R * K;
    constexpr size_t kBlob = 3342336, kPool = 1700ull << 20;
    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    std::vector<void*> trash;
    const auto a = [&](size_t b) {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(b, 256)) != cudaSuccess) throw std::runtime_error("batch bench: no device memory");
        trash.push_back(p);
        return (uint8_t*) p;
    };
    Rng rng(7);
    // a 33 MB random pattern repeated over each pool: blocks of 17 bytes (MXFP4) and of 132 (MXFP8)
    const auto fill = [&](size_t bytes, size_t block, int scales, uint8_t mask) {
        uint8_t* d = a(bytes);
        const size_t chunk = block * 250000;
        std::vector<uint8_t> h(chunk);
        for (size_t o = 0; o < chunk; ++o) h[o] = o % block < (size_t) scales ? (uint8_t) (119 + (rng.next() & 3)) : (uint8_t) (rng.next() & mask);
        for (size_t o = 0; o < bytes; o += chunk) cudaMemcpy(d + o, h.data(), std::min(chunk, bytes - o), cudaMemcpyHostToDevice);
        return d;
    };
    uint8_t* blobs = fill((size_t) NE * kBlob, 17, 1, 0xff);
    uint8_t* w8 = fill(kPool, 132, 4, 0xbf);
    std::vector<uint16_t> bh(E * 4096);
    for (uint16_t& v : bh) v = (uint16_t) (0x3c00 | (rng.next() & 0x80ff));
    uint16_t* wb = (uint16_t*) a(bh.size() * 2);
    cudaMemcpy(wb, bh.data(), bh.size() * 2, cudaMemcpyHostToDevice);
    std::vector<float> xh((size_t) R * 12288);
    for (float& v : xh) v = (rng.unit() * 2 - 1) * 4;
    float* x = (float*) a(xh.size() * 4);
    cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice);
    float* y = (float*) a((size_t) R * 262144 * 4);
    void *xq = a((size_t) R * 12288 / 32 * 36), *xp = a(bk::native_mxfp8_packed_bytes(12288, R)), *act = a(mx::act_bytes(P, F)), *act2 = a(mx::act_bytes(P, F));
    unsigned long long *tu = (unsigned long long*) a(NE * 8), *td = (unsigned long long*) a(NE * 8);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, F);
    bk::native_expert_gateless(L, 16.f);
    L.colmajor_down = true;
    std::vector<unsigned long long> uh(NE), dh(NE);
    for (int e = 0; e < NE; ++e) uh[e] = (unsigned long long) (blobs + e * kBlob) + L.up_off, dh[e] = (unsigned long long) (blobs + e * kBlob) + L.down_off;
    std::vector<unsigned long long> bhp(NE);
    for (int e = 0; e < NE; ++e) bhp[e] = (unsigned long long) (blobs + e * kBlob);
    unsigned long long* tb = (unsigned long long*) a(NE * 8);
    cudaMemcpy(tu, uh.data(), NE * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(td, dh.data(), NE * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(tb, bhp.data(), NE * 8, cudaMemcpyHostToDevice);
    int32_t* ids = (int32_t*) a(P * 4);
    auto* gp = (unsigned long long*) a(P * 8);
    auto *gs = (int32_t*) a((P + 2) * 4), *gn = (int32_t*) a(64), *gd = (int32_t*) a(P * 4), *gt = (int32_t*) a(P * 4);
    void* scr = a(bk::native_expert_scratch_bytes(L, P));
    void* ss = a(bk::moe_sort_scratch(P, NE));
    auto *bo = (int32_t*) a((NE + 1) * 4), *blk = (int32_t*) a((NE + 1) * 4), *tk = (int32_t*) a(P * 4), *ds = (int32_t*) a(P * 4);
    float *ex = (float*) a((size_t) P * LT * 4), *rw = (float*) a(P * 4), *lat = (float*) a((size_t) R * LT * 4);
    std::vector<float> one(P, 0.1f);
    cudaMemcpy(rw, one.data(), P * 4, cudaMemcpyHostToDevice);
    float* norm = (float*) a(LT * 4);
    cudaMemcpy(norm, one.data(), LT * 4, cudaMemcpyHostToDevice);
    bk::wgemm::Workspace ws;
    {
        bk::wgemm::Call c;
        c.fmt = bk::wgemm::Format::Bf16, c.K = E, c.m[0].rows = 3072;
        size_t f = 0, t = 0;
        bk::wgemm::workspace_need(c, f, t);
        ws.partial_floats = 2 * f + 1024, ws.tickets_n = 2 * t + 1024;
        ws.partial = (float*) a(ws.partial_floats * 4), ws.tickets = (int32_t*) a(ws.tickets_n * 4);
        cudaMemset(ws.tickets, 0, ws.tickets_n * 4);
    }
    const auto time = [&](auto&& fn) {   // the best of three rounds of 24 calls, by the GPU's clock
        double best = 1e30;
        const bk::PdlScope pdl(true, true);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0), cudaEventCreate(&e1);
        for (int r = 0; r < 4; ++r) {
            cudaEventRecord(e0, st);
            for (int i = 0; i < 24; ++i) fn(i);
            cudaEventRecord(e1, st);
            if (cudaEventSynchronize(e1) != cudaSuccess) throw std::runtime_error("batch bench: a kernel failed");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r) best = std::min(best, ms * 1000.0 / 24);
        }
        cudaEventDestroy(e0), cudaEventDestroy(e1);
        return best;
    };
    const auto w_at = [&](int i, size_t bytes) { return w8 + ((size_t) i * 7 % 24) * ((kPool - bytes) / 24 / 2112 * 2112); };
    const auto line = [](const char* n, int rows, double d, double t) { std::printf("%-28s rows %3d  decode %8.1f us  tensor %8.1f us  x%.2f\n", n, rows, d, t, d / t); std::fflush(stdout); };
    struct Shape { const char* n; int k, r; };
    for (int rows : {8, 16, 32, 48, 64, 96}) {
        for (const Shape s : {Shape{"gdp in 18432x3072", 3072, 18432}, Shape{"gdp out 3072x1536", 1536, 3072}, Shape{"head 262144x3072", 3072, 262144}}) {
            const size_t bytes = (size_t) s.r * s.k / 128 * 132;
            const double d = time([&](int i) {
                bk::native_quantize_q8_1(x, xq, s.k, rows, st);
                if (rows > 16) {
                    bk::native_mxfp8_pack_act(xq, xp, s.k, rows, st);
                    bk::native_mxfp8_mmvq_packed(w_at(i, bytes), xp, y, s.k, s.r, rows, st);
                } else bk::native_mxfp8_mmvq(w_at(i, bytes), xq, y, s.k, s.r, rows, st);
            });
            const double t = time([&](int i) {
                mx::quantize_tokens(x, rows, s.k, s.k, act, st);
                const mx::DenseOut o{w_at(i, bytes), s.r, y, s.r};
                mx::dense(&o, 1, s.k, act, rows, false, st);
            });
            line(s.n, rows, d, t);
        }
        for (const Shape s : {Shape{"bf16 96x3072", 3072, 96}, Shape{"bf16 512x3072", 3072, 512}, Shape{"bf16 3072x768", 768, 3072}}) {
            const double d = time([&](int) { bk::bf16_gemv_fp32_mmvf_multi(x, s.k, wb, y, s.r, s.k, s.r, rows, st); });
            const double t = time([&](int) {
                bk::wgemm::pack(x, s.k, s.k, rows, act, st);
                bk::wgemm::Call c;
                c.fmt = bk::wgemm::Format::Bf16, c.K = s.k;
                c.m[0].w = (const uint8_t*) wb, c.m[0].rows = s.r, c.m[0].y = y, c.m[0].ld_y = s.r;
                bk::wgemm::gemm(c, act, rows, ws, st);
            });
            line(s.n, rows, d, t);
        }
        for (double skew : {0.0, 0.7}) {   // the experts' popularity: even, or falling with rank
            std::vector<int32_t> ih((size_t) rows * K);
            std::vector<double> cdf(NE);
            double sum = 0;
            for (int e = 0; e < NE; ++e) cdf[e] = sum += std::pow(e + 1.0, -skew);
            std::vector<char> hit(NE, 0);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < K; ++j) {
                    int e;
                    do e = (int) (std::lower_bound(cdf.begin(), cdf.end(), (double) rng.unit() * sum) - cdf.begin()), e = std::min(e, NE - 1);
                    while (std::find(&ih[(size_t) r * K], &ih[(size_t) r * K] + j, e) != &ih[(size_t) r * K] + j);
                    ih[(size_t) r * K + j] = e, hit[e] = 1;
                }
            cudaMemcpy(ids, ih.data(), ih.size() * 4, cudaMemcpyHostToDevice);
            const int pairs = rows * K;
            const double d = time([&](int) {
                bk::native_quantize_q8_1(x, xq, LT, rows, st);
                bk::moe_plan(ids, rows, K, NE, tb, gp, gs, gn, gd, gt, st);
                bk::native_expert_grouped(L, gp, gs, gn, gd, gt, std::min(pairs, NE), pairs, xq, scr, ex, st);
                latent_combine(ex, rw, rows, K, LT, norm, 1e-5f, lat, st);
            });
            const double t = time([&](int) {
                mx::quantize_tokens(x, rows, LT, LT, act, st);
                bk::moe_sort(ids, rows, K, NE, ss, bo, tk, ds, nullptr, st);
                mx::plan_blocks_w4(bo, NE, blk, st);
                mx::Product up;
                up.blobs = tu, up.w_rows = F, up.w_cols = LT, up.n = NE, up.act = act, up.act_rows = rows, up.bounds = bo, up.blk_off = blk;
                up.blocks = mx::max_blocks_w4(pairs, NE), up.ids = tk, up.w_mxfp4 = true, up.relu2_act = act2, up.relu2_rows = pairs, up.relu2_cap = 16.f;
                mx::run(up, st);
                mx::Product dn = up;
                dn.relu2_act = nullptr, dn.colmajor_w4 = true, dn.blobs = td, dn.w_rows = LT, dn.w_cols = F, dn.act = act2, dn.act_rows = pairs;
                dn.ids = nullptr, dn.dst_ids = ds, dn.dst = ex, dn.ld_dst = LT;
                mx::run(dn, st);
                latent_combine(ex, rw, rows, K, LT, norm, 1e-5f, lat, st);
            });
            char n[64];
            std::snprintf(n, sizeof n, "experts, %d used (skew %.1f)", (int) std::count(hit.begin(), hit.end(), 1), skew);
            line(n, rows, d, t);
        }
    }
    kernel_test::ck("batch bench");
    for (void* p : trash) cudaFree(p);
    cudaStreamDestroy(st);
}

}  // namespace basalt::models::mistral5::batch_bench_detail
