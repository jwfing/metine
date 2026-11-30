#include "inkling_gpu.h"

#include "dequant.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace {

const uint32_t kTopMax = 32, kChunk = 64, kHead = 128;
const uint32_t kSlotH = 4, kSlotPre = 5, kSlots = 6, kMixSlices = 9;

struct MixParams {
    uint32_t h, n, nq, layers, tmax;
    uint32_t idx[8];
};

struct CtrlParams {
    uint32_t h, rank, nc, x_stride, msg0, x_tok, m_tok;
};

struct Q8Params {
    uint32_t k, rows, nseg, mode;
    uint32_t seg_end[4], seg_w[4], seg_row0[4], seg_in[4], seg_norm[4];
    float eps, cap, conv_scale;
    uint32_t conv, block_start;
};

struct AttnParams {
    uint32_t hq, hkv, pos, lo, cap, n_chunks, ext, d_rel, full, conv;
    uint32_t off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
    float tau, qk_clip, rel_clip, eps, conv_scale, scale;
};

struct RouteParams {
    uint32_t experts, k, top_k;
    float scale;
    uint32_t norm;
    float eps;
};

struct MoeParams {
    uint32_t rows, k, top_k, expert_rows;
    float gate_cap, up_cap;
    uint32_t mx, conv;
    float conv_scale;
};

struct EmbedParams {
    uint32_t k, slot;
};

struct NormBParams {
    uint32_t k, nin, in_tok;
    float eps;
};

struct AttnBParams {
    uint32_t hq, hkv, pos0, T, cap, window, ext, d_rel, full, conv, in_tok, log;
    uint32_t off_q, off_k, off_v, off_gate, off_r, off_sink, off_kd, off_vd;
    float alpha, floor_n, qk_clip, rel_clip, eps, conv_scale, scale;
};

struct GemmF32Params {
    uint32_t k, lda, ldb, ldc;
};

struct CtrlBParams {
    uint32_t h, nc, x_stride, msg0, x_tok, m_tok, tmax;
};

struct ResParams {
    uint32_t h, T, mode, top_k, conv, block_start;
    float conv_scale;
    uint32_t log;
};

struct RollParams {
    uint32_t kv, h, keep, rows;
};

}

InkTune InkTune::defaults(bool tensor) {
    InkTune t;
    if (!tensor) t.attn_scalar = t.expert_gemv = UINT32_MAX, t.dense_mm = true;
    return t;
}

void InkTune::apply(const std::string &spec) {
    for (size_t b = 0; b <= spec.size();) {
        size_t e = spec.find(',', b);
        if (e == std::string::npos) e = spec.size();
        if (e == b) MINF_FAIL("inkling tune: empty entry in '%s'", spec.c_str());
        const std::string item = spec.substr(b, e - b), key = item.substr(0, item.find('=')), val = item.find('=') == std::string::npos ? "" : item.substr(item.find('=') + 1);
        uint32_t v = UINT32_MAX;
        if (val != "all") {
            if (val.empty() || val.find_first_not_of("0123456789") != std::string::npos || val.size() > 9) MINF_FAIL("inkling tune: bad value in '%s'", item.c_str());
            v = (uint32_t)std::stoul(val);
        }
        if (key == "chunk" && (v == kInkPrefillMax || v == kInkPrefillMax / 2 || v == kInkPrefillMax / 4)) chunk = v;
        else if (key == "dense_gemv") dense_gemv = v;
        else if (key == "attn_scalar") attn_scalar = v;
        else if (key == "expert_gemv") expert_gemv = v;
        else if (key == "dense_mm" && v <= 1) dense_mm = v;
        else MINF_FAIL("inkling tune: bad entry '%s' (keys chunk=2048|1024|512, dense_gemv, attn_scalar, expert_gemv = N|all, dense_mm=0|1)", item.c_str());
        b = e + 1;
    }
}

std::string InkTune::spec() const {
    auto n = [](uint32_t v) { return v == UINT32_MAX ? std::string("all") : std::to_string(v); };
    return "chunk=" + std::to_string(chunk) + ",dense_gemv=" + n(dense_gemv) + ",attn_scalar=" + n(attn_scalar) + ",expert_gemv=" + n(expert_gemv) +
           ",dense_mm=" + (dense_mm ? "1" : "0");
}

std::string InkTune::path(const std::string &dir, const Device &d, bool tensor) {
    std::string name;
    for (char ch : d.name) name += isalnum((unsigned char)ch) ? ch : '-';
    return dir + "/tune-" + name + "-" + std::to_string(d.cores) + "c" + (tensor ? "" : "-fallback") + ".txt";
}

InklingGpu::InklingGpu(const std::string &dir, uint32_t max_ctx_, bool tune_file)
    : cfg(load_inkling_config(dir)), wf(load_weights(dir)), gpu(minf_metallib()), max_ctx(max_ctx_) {
    const InklingConfig &c = cfg;
    if (wf.format != "mtw" || std::find(wf.st_meta.begin(), wf.st_meta.end(), std::make_pair(std::string("model"), std::string("inkling2_loop"))) == wf.st_meta.end())
        MINF_FAIL("inkling gpu: %s is not an inkling mtw directory (run minf convert)", dir.c_str());
    if (c.head_dim != (int)kHead || c.heads != 3 * c.kv_heads || c.d_rel > 16 || c.d_rel % 8 || c.experts > 256 || c.experts % 32 || c.top_k > 32 || c.hidden % 256 ||
        c.ffn % 32 || c.gate_rank % 32 || 3 * c.hidden > 4 * 1728 || c.heads * (int)kHead > 4 * 1728 || c.layers % c.block || c.layers / c.block > 4 || c.loop_start % c.block ||
        c.loop_end - c.loop_start != 2 * c.block || c.conv < 2 || c.conv > 9 || max_ctx == 0)
        MINF_FAIL("inkling gpu: unsupported dimensions or loop structure");
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("inkling gpu: missing tensor %s", n.c_str());
        return it->second;
    };
    const uint32_t H = c.hidden, Q = c.heads * kHead, KV = c.kv_heads * kHead, KC = c.conv, R = c.heads * c.d_rel, DY = c.kv_heads * KC;
    auto want = [&](const std::string &n, DType t, int64_t rows, int64_t cols) {
        const Tensor *x = get(n);
        if (x->dtype != t || tensor_rows(*x) != rows || tensor_cols(*x) != cols)
            MINF_FAIL("inkling gpu: %s is %s %lldx%lld, expected %s %lldx%lld", n.c_str(), dtype_name(x->dtype), (long long)tensor_rows(*x),
                     (long long)tensor_cols(*x), dtype_name(t), (long long)rows, (long long)cols);
        return x;
    };
    auto vec = [&](const std::string &n, int64_t size) { return want(n, DType::F32, 1, size); };
    embed = want("embed", DType::Q8_0, c.vocab, H);
    unembed = want("unembed", DType::Q8_0, c.vocab, H);
    embed_norm = vec("embed_norm", H);
    final_norm = vec("final_norm", H);
    out_query = vec("out_query", H);
    layers.resize(c.layers);
    for (int li = 0; li < c.layers; li++) {
        LayerW &L = layers[li];
        const std::string p = "l" + std::to_string(li) + ".";
        L.full = (li + 1) % c.block == 0;
        L.attn_in = want(p + "attn_in", DType::Q8_0, L.full ? 2 * Q + R + c.heads : 2 * Q + 2 * KV + R + c.heads, H);
        L.attn_out = want(p + "attn_out", DType::Q8_0, H, Q);
        L.norm[0] = vec(p + "norm0", H);
        if (L.full) {
            L.k_in = want(p + "k_in", DType::Q8_0, KV + DY, H);
            L.v_in = want(p + "v_in", DType::Q8_0, KV + DY, H);
            L.norm[1] = vec(p + "norm1", H);
            L.norm[2] = vec(p + "norm2", H);
        }
        L.ffn_norm = vec(p + "ffn_norm", H);
        L.q_scale = vec(p + "q_scale", Q);
        L.rel_scale = vec(p + "rel_scale", R);
        L.rel_proj = vec(p + "rel_proj", (int64_t)c.d_rel * (L.full ? c.rel_extent : c.window));
        const uint32_t ext = L.full ? c.rel_extent : c.window;
        L.rel_pad = gpu.alloc_buffer((uint64_t)c.d_rel * (ext + kRelPad) * 4);
        memset(L.rel_pad.cpu, 0, L.rel_pad.bytes);
        for (int d = 0; d < c.d_rel; d++) memcpy((float *)L.rel_pad.cpu + d * (ext + kRelPad) + 64, (const float *)L.rel_proj->data + (size_t)d * ext, ext * 4);
        L.k_conv = vec(p + "k_conv", (int64_t)KV * KC);
        L.v_conv = vec(p + "v_conv", (int64_t)KV * KC);
        L.attn_conv = vec(p + "attn_conv", (int64_t)H * KC);
        L.ffn_conv = vec(p + "ffn_conv", (int64_t)H * KC);
        if (li > 0) L.attn_query = vec(p + "attn_query", (int64_t)(L.full ? 3 : 1) * H);
        L.ffn_query = vec(p + "ffn_query", H);
        L.router = vec(p + "router", (int64_t)c.experts * H);
        L.router_bias = vec(p + "router_bias", c.experts);
        L.w13 = get(p + "w13.weight");
        L.mx = L.w13->dtype == DType::F8_E4M3;
        const DType wt = L.mx ? DType::F8_E4M3 : DType::U8, st = L.mx ? DType::U8 : DType::F8_E4M3;
        const int64_t gu = (int64_t)c.experts * 2 * c.ffn, dn = (int64_t)c.experts * H;
        L.w13 = want(p + "w13.weight", wt, gu, L.mx ? H : H / 2);
        L.s13 = want(p + "w13.scale", st, gu, L.mx ? H / 32 : H / 16);
        L.w2 = want(p + "w2.weight", wt, dn, L.mx ? c.ffn : c.ffn / 2);
        L.s2 = want(p + "w2.scale", st, dn, L.mx ? c.ffn / 32 : c.ffn / 16);
        if (!L.mx) {
            L.f13 = vec(p + "w13.factor", c.experts);
            L.f2 = vec(p + "w2.factor", c.experts);
        }
        if (li >= c.loop_start && li < c.loop_end)
            for (int k = 0; k < 4; k++) {
                L.ctrl[k][0] = vec(p + "ctrl" + std::to_string(k) + "0", (int64_t)c.gate_rank * 2 * H);
                L.ctrl[k][1] = vec(p + "ctrl" + std::to_string(k) + "1", (int64_t)H * c.gate_rank);
                L.ctrl[k][2] = vec(p + "ctrl" + std::to_string(k) + "2", (int64_t)H * c.gate_rank);
            }
    }
    gpu.map_weights(wf, UINT64_MAX);
    visits.resize(c.visits());
    auto full = [&](int vi) { return layers[vi < c.layers ? vi : c.loop_start + (vi - c.layers) % (c.loop_end - c.loop_start)].full; };
    auto cap = [&](int vi, uint64_t TM) { return (uint32_t)((full(vi) ? max_ctx : std::min<uint64_t>(max_ctx, c.window + TM)) + 31) / 32 * 32; };
    for (int vi = 0; vi < c.visits(); vi++) {
        VisitBufs &V = visits[vi];
        if (full(vi)) {
            V.cap = V.keep = cap(vi, 0);
            V.kc = gpu.alloc_buffer((uint64_t)c.kv_heads * V.cap * kHead * 2);
            V.vc = gpu.alloc_buffer((uint64_t)c.kv_heads * V.cap * kHead * 2);
        }
        V.hist[0] = gpu.alloc_buffer((uint64_t)(KC - 1) * KV * 4);
        V.hist[1] = gpu.alloc_buffer((uint64_t)(KC - 1) * KV * 4);
        V.hist[2] = gpu.alloc_buffer((uint64_t)(KC - 1) * H * 4);
        V.hist[3] = gpu.alloc_buffer((uint64_t)(KC - 1) * H * 4);
        for (int j = 0; j < 4; j++) V.hlog[j] = gpu.alloc_buffer((uint64_t)(KC - 1 + kSpecMax) * (j < 2 ? KV : H) * 4);
    }
    const uint32_t core = c.loop_end - c.loop_start, P = 2 * Q + 2 * KV + R + c.heads + 2 * DY;
    slots = gpu.alloc_buffer((uint64_t)kSlots * H * 4);
    mixed = gpu.alloc_buffer(3 * H * 4);
    src = gpu.alloc_buffer(3 * H * 4);
    proj = gpu.alloc_buffer(P * 4);
    q = gpu.alloc_buffer(Q * 4);
    r = gpu.alloc_buffer(R * 4);
    part = gpu.alloc_buffer((uint64_t)c.heads * ((max_ctx + kChunk - 1) / kChunk) * (kHead + 4) * 4);
    att = gpu.alloc_buffer(Q * 4);
    msgs = gpu.alloc_buffer((uint64_t)core * 4 * H * 4);
    msgq = gpu.alloc_buffer((uint64_t)core * 4 * H * 4);
    z = gpu.alloc_buffer(3 * c.gate_rank * 4);
    scores = gpu.alloc_buffer(c.experts * 4);
    counter = gpu.alloc_buffer(4);
    ids = gpu.alloc_buffer(c.top_k * 4);
    wts = gpu.alloc_buffer(c.top_k * 4);
    xn = gpu.alloc_buffer(H * 4);
    act = gpu.alloc_buffer((uint64_t)c.top_k * c.ffn * 4);
    logits = gpu.alloc_buffer((uint64_t)c.vocab_unpadded * 4);
    top = gpu.alloc_buffer(kTopGroups * kTopMax * 8);
    seen = gpu.alloc_buffer(c.vocab);
    scratch_seen = gpu.alloc_buffer(c.vocab);
    tokens = gpu.alloc_buffer(16);
    offs = gpu.alloc_buffer((c.experts + 1) * 4);
    plog = gpu.alloc_buffer((uint64_t)kSpecMax * c.vocab_unpadded * 4);
    vtok = gpu.alloc_buffer(kSpecMax * 4);
    GpuBuf *const pbufs[] = {&pslots, &pmixed, &psrc, &pproj, &pq,    &pr, &patt, &pmsgs, &pz, &pscores, &pcounter, &pids, &pwts, &pxn,
                             &list,   &chunks, &pact, &pxg,   &pag,   &ppart, &py, &pnorm, &pnorm_h, &pu, &pfg, &patt_h, &ptok, &pfeat};
    auto psizes = [&](uint64_t TM) {
        return std::array<uint64_t, std::size(pbufs)>{kSlots * TM * H * 4, 3 * TM * H * 4, 3 * TM * H * 4, TM * P * 4, TM * Q * 4, TM * R * 4,
                                                       TM * Q * 4, TM * core * 4 * H * 4, TM * 3 * c.gate_rank * 4, TM * c.experts * 4, TM * 4,
                                                       TM * c.top_k * 4, TM * c.top_k * 4, TM * H * 4, TM * c.top_k * 4,
                                                       (1 + 2 * (TM * c.top_k / 64 + c.experts)) * 4, TM * c.top_k * c.ffn * 4,
                                                       (TM * c.top_k + 64) * H * 2, (TM * c.top_k + 64) * c.ffn * 2, TM * c.top_k * H * 4, TM * H * 4,
                                                       TM * 3 * H * 4, TM * 3 * H * 2, 3 * TM * 2 * H * 4, 3 * TM * 2 * H * 4, TM * Q * 2, TM * 4,
                                                       4 * TM * H * 4};
    };
    auto chunk_bytes = [&](uint64_t TM) {
        uint64_t b = 0;
        for (uint64_t x : psizes(TM)) b += x;
        for (int vi = 0; vi < c.visits(); vi++)
            if (!full(vi)) b += 2ull * c.kv_heads * cap(vi, TM) * kHead * 2;
        return b;
    };
    tensor = gpu.device.tensor;
    for (const char *k : {"ink_q8_m2d", "ink_attn_b", "moe_gate_up_mm", "moe_down_mm"}) tensor = tensor && gpu.has_pipeline(k);
    if (!tensor) MINF_LOG("inkling gpu: matmul2d kernels unavailable, prefill uses the simdgroup / GEMV fallback (slower)");
    tune = InkTune::defaults(tensor);
    if (const std::string tp = InkTune::path(dir, gpu.device, tensor); tune_file && std::filesystem::exists(tp)) {
        std::ifstream f(tp);
        std::string line;
        if (!std::getline(f, line)) MINF_FAIL("inkling gpu: cannot read %s", tp.c_str());
        tune.apply(line);
        MINF_LOG("inkling gpu: tuning from %s", tp.c_str());
    }
    if (const char *e = getenv("MINF_INK_TUNE")) tune.apply(e);
    if (!tensor && (tune.attn_scalar != UINT32_MAX || tune.expert_gemv != UINT32_MAX || (!tune.dense_mm && tune.dense_gemv != UINT32_MAX)))
        MINF_FAIL("inkling gpu: tuning '%s' needs matmul2d kernels, which are unavailable", tune.spec().c_str());
    const uint64_t base = gpu.allocated(), limit = gpu.device.working_set;
    chunk = 0;
    for (uint32_t TM = tune.chunk; TM >= kInkPrefillMax / 4; TM /= 2)
        if (base + chunk_bytes(TM) <= limit) {
            chunk = TM;
            break;
        }
    if (!chunk)
        MINF_FAIL("inkling gpu: needs %.2f GB (weights and fixed buffers %.2f GB, prefill chunk %u %.2f GB), GPU working set is %.2f GB; lower --ctx or use a "
                 "machine with more memory",
                 (base + chunk_bytes(kInkPrefillMax / 4)) / 1e9, base / 1e9, kInkPrefillMax / 4, chunk_bytes(kInkPrefillMax / 4) / 1e9, limit / 1e9);
    const auto sizes = psizes(chunk);
    for (size_t i = 0; i < sizes.size(); i++) *pbufs[i] = gpu.alloc_buffer(sizes[i]);
    uint64_t kv_bytes = 0;
    for (int vi = 0; vi < c.visits(); vi++) {
        VisitBufs &V = visits[vi];
        if (!full(vi)) {
            V.cap = cap(vi, chunk);
            V.keep = c.window;
            V.kc = gpu.alloc_buffer((uint64_t)c.kv_heads * V.cap * kHead * 2);
            V.vc = gpu.alloc_buffer((uint64_t)c.kv_heads * V.cap * kHead * 2);
        }
        kv_bytes += V.kc.bytes * 2;
    }
    const uint64_t estimate = base + chunk_bytes(chunk);
    for (int j = 0; j < (int)core; j++) {
        const Tensor *t = vec("l" + std::to_string(c.loop_start + j) + ".msg_query", 4 * (int64_t)H);
        memcpy(msgq.cpu + (uint64_t)j * 4 * H * 4, t->data, t->bytes);
    }
    reset();
    gpu.check_budget("inkling gpu");
    tune.chunk = chunk;
    MINF_LOG("inkling gpu: prefill tuning %s", tune.spec().c_str());
    MINF_LOG("inkling gpu: prefill chunk %u, GPU memory %.2f GB (estimated %.2f GB), working set %.2f GB", chunk,
            gpu.allocated() / 1e9, estimate / 1e9, limit / 1e9);
    MINF_LOG("inkling gpu: %d visits, ctx %u, KV caches %.2f GB", c.visits(), max_ctx, kv_bytes / 1e9);
}

void InklingGpu::reset() {
    for (VisitBufs &V : visits)
        for (GpuBuf &b : V.hist) memset(b.cpu, 0, b.bytes);
    memset(counter.cpu, 0, 4);
    memset(pcounter.cpu, 0, pcounter.bytes);
    memset(seen.cpu, 0, seen.bytes);
    pos = 0;
}

void InklingGpu::warmup() {
    const int32_t t = 0;
    step(prefill(&t, 1));
    reset();
}

std::vector<float> InklingGpu::read_logits() const {
    const float *p = (const float *)logits.cpu;
    return std::vector<float>(p, p + cfg.vocab_unpadded);
}

int32_t InklingGpu::step(int32_t token) {
    if (token < 0 || token >= cfg.vocab_unpadded) MINF_FAIL("inkling gpu: token %d out of range", token);
    if ((uint32_t)pos >= max_ctx) MINF_FAIL("inkling gpu: context full (%u)", max_ctx);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_forward(true);
    gpu.end_and_wait();
    pos++;
    return (int32_t)((uint32_t *)tokens.cpu)[1];
}

void InklingGpu::encode_forward(bool generated) {
    const InklingConfig &c = cfg;
    const uint32_t H = c.hidden, core = c.loop_end - c.loop_start;
    const uint64_t slot = slots.addr, h_addr = slot + kSlotH * H * 4;
    EmbedParams ep{H, 0};
    gpu.dispatch("embed_q8_0", (H / 32 + 255) / 256, 1, 256, {gpu.addr(*embed), mixed.addr, tokens.addr}, &ep, sizeof(ep));
    gpu.barrier();
    const float rp[2] = {(float)H, c.eps};
    gpu.dispatch("ink_rmsnorm", 1, 1, 1024, {mixed.addr, gpu.addr(*embed_norm), h_addr}, rp, sizeof(rp));
    gpu.barrier();
    const uint32_t n4 = H / 4;
    for (int li = 0; li < c.loop_start; li++) encode_visit(li, li, -1);
    gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {h_addr, slot + kSlotPre * H * 4}, &n4, 4);
    gpu.barrier();
    for (int li = c.loop_start; li < c.loop_end; li++) encode_visit(li, li, -1);
    for (int p = 1; p < c.passes; p++) {
        MixParams mp{H, 2, 4, core, 1, {(uint32_t)(c.loop_start / c.block + 1), kSlotH}};
        gpu.dispatch("ink_mix", 4 * kMixSlices, core, 256, {slot, msgq.addr, msgs.addr}, &mp, sizeof(mp));
        gpu.barrier();
        gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {slot + kSlotPre * H * 4, h_addr}, &n4, 4);
        gpu.barrier();
        for (int j = 0; j < (int)core; j++) encode_visit(c.loop_start + j, c.layers + (p - 1) * core + j, j);
    }
    for (int li = c.loop_end; li < c.layers; li++) encode_visit(li, li, -1);
    encode_final(generated);
}

void InklingGpu::encode_final(bool generated) {
    const InklingConfig &c = cfg;
    const uint32_t H = c.hidden;
    const uint64_t slot = slots.addr, h_addr = slot + kSlotH * H * 4;
    MixParams mp{H, (uint32_t)(c.layers / c.block + 1), 1, 1, 1, {}};
    for (int b = 0; b < c.layers / c.block; b++) mp.idx[b] = b;
    mp.idx[c.layers / c.block] = kSlotH;
    gpu.dispatch("ink_mix", kMixSlices, 1, 256, {slot, gpu.addr(*out_query), mixed.addr}, &mp, sizeof(mp));
    gpu.barrier();
    Q8Params up{H, (uint32_t)c.vocab_unpadded, 1, 2, {(uint32_t)c.vocab_unpadded}, {0}, {0}, {0}, {0}, c.eps, c.final_softcap, 0, 0, 0};
    const uint64_t un = gpu.addr(*unembed), fn = gpu.addr(*final_norm);
    gpu.dispatch("ink_q8", ((uint32_t)c.vocab_unpadded + 63) / 32, 1, 256, {un, un, un, mixed.addr, fn, fn, fn, logits.addr, fn, logits.addr, h_addr, h_addr},
                 &up, sizeof(up));
    gpu.barrier();
    SampleParams sp{(uint32_t)c.vocab_unpadded, 1, kTopGroups, 1, generated ? presence : 0.0f, generated ? repetition : 1.0f};
    const uint64_t sn = generated ? seen.addr : scratch_seen.addr;
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr, sn, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
    gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, sn}, &sp, sizeof(sp));
}

void InklingGpu::encode_visit(int li, int vi, int msg_layer) {
    const InklingConfig &c = cfg;
    const LayerW &L = layers[li];
    VisitBufs &V = visits[vi];
    const uint32_t H = c.hidden, Q = c.heads * kHead, KV = c.kv_heads * kHead, R = c.heads * c.d_rel, S = c.heads, KC = c.conv, DY = c.kv_heads * KC;
    const uint64_t slot = slots.addr, h_addr = slot + kSlotH * H * 4;
    const uint32_t nb_attn = li == 0 ? 0 : (li - 1) / c.block + 1, nb_ffn = li / c.block + 1, nq = L.full ? 3 : 1;
    uint64_t in = h_addr;
    if (li > 0) {
        MixParams mp{H, nb_attn + 1, nq, 1, 1, {}};
        for (uint32_t b = 0; b < nb_attn; b++) mp.idx[b] = b;
        mp.idx[nb_attn] = kSlotH;
        gpu.dispatch("ink_mix", nq * kMixSlices, 1, 256, {slot, gpu.addr(*L.attn_query), mixed.addr}, &mp, sizeof(mp));
        gpu.barrier();
        in = mixed.addr;
    }
    const bool ctrl = msg_layer >= 0;
    auto control = [&](uint32_t nc, uint32_t first, uint32_t x_stride, uint64_t x) {
        CtrlParams cp{H, (uint32_t)c.gate_rank, nc, x_stride, (uint32_t)msg_layer * 4 + first, 0, 0};
        auto wa = [&](uint32_t k, uint32_t part) { return gpu.addr(*L.ctrl[first + std::min(k, nc - 1)][part]); };
        gpu.dispatch("ink_ctrl_down", (nc * c.gate_rank + 7) / 8, 1, 256, {wa(0, 0), wa(1, 0), wa(2, 0), x, msgs.addr, z.addr}, &cp, sizeof(cp));
        gpu.barrier();
        gpu.dispatch("ink_ctrl_apply", (H + 255) / 256, nc, 256,
                     {wa(0, 1), wa(1, 1), wa(2, 1), wa(0, 2), wa(1, 2), wa(2, 2), x, msgs.addr, z.addr, src.addr}, &cp, sizeof(cp));
        gpu.barrier();
    };
    if (ctrl) {
        control(3, 0, L.full ? H : 0, in);
        in = src.addr;
    }
    Q8Params pp{H, 0, 0, 0, {}, {}, {}, {}, {}, c.eps, 0, 0, 0, 0};
    AttnParams ap{};
    const uint64_t n0 = gpu.addr(*L.norm[0]);
    uint64_t w[3] = {gpu.addr(*L.attn_in), gpu.addr(*L.attn_in), gpu.addr(*L.attn_in)}, nw[3] = {n0, n0, n0};
    if (L.full) {
        const uint32_t a = 2 * Q + R + S;
        pp.rows = a + 2 * (KV + DY);
        pp.nseg = 3;
        const uint32_t ends[3] = {a, a + KV + DY, a + 2 * (KV + DY)};
        for (int s = 0; s < 3; s++) pp.seg_end[s] = ends[s], pp.seg_w[s] = s, pp.seg_in[s] = s, pp.seg_norm[s] = s;
        w[1] = gpu.addr(*L.k_in);
        w[2] = gpu.addr(*L.v_in);
        nw[1] = gpu.addr(*L.norm[1]);
        nw[2] = gpu.addr(*L.norm[2]);
        ap.off_q = 0, ap.off_gate = Q, ap.off_r = 2 * Q, ap.off_sink = 2 * Q + R, ap.off_k = a, ap.off_kd = a + KV, ap.off_v = a + KV + DY,
        ap.off_vd = a + 2 * KV + DY;
    } else {
        pp.rows = 2 * Q + 2 * KV + R + S;
        pp.nseg = ctrl ? 4 : 1;
        const uint32_t ends[4] = {Q, Q + KV, Q + 2 * KV, pp.rows}, ins[4] = {0, 1, 2, 0};
        for (uint32_t s = 0; s < pp.nseg; s++)
            pp.seg_end[s] = ctrl ? ends[s] : pp.rows, pp.seg_row0[s] = s ? ends[s - 1] : 0, pp.seg_in[s] = ctrl ? ins[s] : 0;
        ap.off_q = 0, ap.off_k = Q, ap.off_v = Q + KV, ap.off_gate = Q + 2 * KV, ap.off_r = 2 * Q + 2 * KV, ap.off_sink = 2 * Q + 2 * KV + R;
    }
    gpu.dispatch("ink_q8", (pp.rows + 63) / 32, 1, 256, {w[0], w[1], w[2], in, nw[0], nw[1], nw[2], proj.addr, n0, proj.addr, h_addr, h_addr}, &pp, sizeof(pp));
    gpu.barrier();
    const uint32_t p32 = (uint32_t)pos, lo = L.full || p32 + 1 <= (uint32_t)c.window ? 0 : p32 + 1 - c.window, used = (p32 - lo + kChunk) / kChunk;
    ap.hq = c.heads, ap.hkv = c.kv_heads, ap.pos = p32, ap.lo = lo, ap.cap = V.cap, ap.n_chunks = (max_ctx + kChunk - 1) / kChunk;
    ap.ext = L.full ? c.rel_extent : c.window, ap.d_rel = c.d_rel, ap.full = L.full, ap.conv = KC;
    ap.tau = 1.0f + c.log_alpha * std::log(std::max((float)(pos + 1) / c.log_floor, 1.0f));
    ap.qk_clip = c.qk_clip, ap.rel_clip = c.rel_clip, ap.eps = c.eps, ap.conv_scale = 1.0f / std::sqrt((float)((L.full ? 2 : 1) * KC + 1));
    ap.scale = 1.0f / std::sqrt((float)kHead);
    gpu.dispatch("ink_attn_prep", c.heads + c.kv_heads, 1, kHead,
                 {proj.addr, gpu.addr(*L.q_scale), gpu.addr(*L.rel_scale), gpu.addr(*L.k_conv), gpu.addr(*L.v_conv), V.hist[0].addr, V.hist[1].addr, q.addr,
                  r.addr, V.kc.addr, V.vc.addr},
                 &ap, sizeof(ap));
    gpu.barrier();
    gpu.dispatch("ink_attn_partial", c.kv_heads, used, 128, {q.addr, r.addr, gpu.addr(*L.rel_proj), V.kc.addr, V.vc.addr, part.addr}, &ap, sizeof(ap));
    gpu.barrier();
    gpu.dispatch("ink_attn_combine", c.heads, 1, kHead, {part.addr, proj.addr, att.addr}, &ap, sizeof(ap));
    gpu.barrier();
    const float post_scale = 1.0f / std::sqrt((float)(KC + 1));
    const uint64_t ao = gpu.addr(*L.attn_out);
    Q8Params op{Q, H, 1, 1, {H}, {0}, {0}, {0}, {3}, c.eps, 0, post_scale, KC, li % c.block == 0};
    gpu.dispatch("ink_q8", (H + 63) / 32, 1, 256,
                 {ao, ao, ao, att.addr, n0, n0, n0, h_addr, gpu.addr(*L.attn_conv), V.hist[2].addr, h_addr, slot + (uint64_t)(li / c.block) * H * 4}, &op,
                 sizeof(op));
    gpu.barrier();
    MixParams mp{H, nb_ffn + 1, 1, 1, 1, {}};
    for (uint32_t b = 0; b < nb_ffn; b++) mp.idx[b] = b;
    mp.idx[nb_ffn] = kSlotH;
    gpu.dispatch("ink_mix", kMixSlices, 1, 256, {slot, gpu.addr(*L.ffn_query), mixed.addr}, &mp, sizeof(mp));
    gpu.barrier();
    uint64_t fin = mixed.addr;
    if (ctrl) {
        control(1, 3, 0, mixed.addr);
        fin = src.addr;
    }
    RouteParams rp{(uint32_t)c.experts, H, (uint32_t)c.top_k, c.route_scale, 1, c.eps};
    gpu.dispatch("moe_route", (c.experts + 7) / 8, 1, 256,
                 {gpu.addr(*L.router), gpu.addr(*L.router_bias), fin, scores.addr, counter.addr, ids.addr, wts.addr, gpu.addr(*L.ffn_norm), xn.addr}, &rp,
                 sizeof(rp));
    gpu.barrier();
    const uint64_t f13 = L.mx ? gpu.addr(*L.s13) : gpu.addr(*L.f13), f2 = L.mx ? gpu.addr(*L.s2) : gpu.addr(*L.f2);
    MoeParams gp{(uint32_t)c.ffn, H, (uint32_t)c.top_k, 2 * (uint32_t)c.ffn, c.gate_softcap, c.up_softcap, L.mx, 0, 0};
    gpu.dispatch("moe_gate_up", (c.ffn + 3) / 4, c.top_k, 64, {gpu.addr(*L.w13), gpu.addr(*L.s13), f13, ids.addr, xn.addr, act.addr}, &gp, sizeof(gp));
    gpu.barrier();
    MoeParams dp{H, (uint32_t)c.ffn, (uint32_t)c.top_k, H, c.gate_softcap, c.up_softcap, L.mx, KC, post_scale};
    gpu.dispatch("moe_down", (H + 7) / 8, 1, 64,
                 {gpu.addr(*L.w2), gpu.addr(*L.s2), f2, ids.addr, wts.addr, act.addr, h_addr, gpu.addr(*L.ffn_conv), V.hist[3].addr}, &dp, sizeof(dp));
    gpu.barrier();
}

int32_t InklingGpu::prefill(const int32_t *toks, uint32_t n) {
    if (n == 0) MINF_FAIL("inkling gpu: empty prefill");
    if ((uint64_t)pos + n > max_ctx) MINF_FAIL("inkling gpu: prefill of %u tokens at position %d exceeds context %u", n, pos, max_ctx);
    for (uint32_t i = 0; i < n; i++)
        if (toks[i] < 0 || toks[i] >= cfg.vocab_unpadded) MINF_FAIL("inkling gpu: token %d out of range", toks[i]);
    for (uint32_t t0 = 0; t0 < n; t0 += chunk) {
        const uint32_t T = std::min(chunk, n - t0);
        if (T <= kInkSmallPrefill) {
            for (uint32_t i = 0; i < T; i++) {
                ((uint32_t *)tokens.cpu)[0] = (uint32_t)toks[t0 + i];
                gpu.begin();
                encode_forward(false);
                gpu.end_and_wait();
                pos++;
            }
            continue;
        }
        memcpy(ptok.cpu, toks + t0, T * 4);
        gpu.begin();
        encode_chunk(T);
        if (t0 + T == n) {
            const uint32_t H = cfg.hidden, n4 = H / 4;
            for (uint32_t s = 0; s < kSlots; s++)
                gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {pslots.addr + ((uint64_t)s * chunk + T - 1) * H * 4, slots.addr + (uint64_t)s * H * 4},
                             &n4, 4);
            gpu.barrier();
            encode_final(false);
        }
        gpu.end_and_wait();
        pos += (int)T;
    }
    return (int32_t)((uint32_t *)tokens.cpu)[1];
}

void InklingGpu::encode_chunk(uint32_t T) {
    const InklingConfig &c = cfg;
    const uint32_t H = c.hidden, core = c.loop_end - c.loop_start, n4 = T * H / 4;
    const uint64_t TM = chunk, h_rows = pslots.addr + kSlotH * TM * H * 4, pre_rows = pslots.addr + kSlotPre * TM * H * 4;
    const uint32_t k = H;
    gpu.dispatch("ink_embed_b", (H / 32 + 63) / 64, T, 64, {gpu.addr(*embed), pmixed.addr, ptok.addr}, &k, 4);
    gpu.barrier();
    const float rp[2] = {(float)H, c.eps};
    gpu.dispatch("ink_rmsnorm", T, 1, 1024, {pmixed.addr, gpu.addr(*embed_norm), h_rows}, rp, sizeof(rp));
    gpu.barrier();
    for (int li = 0; li < c.loop_start; li++) encode_visit_b(li, li, -1, T);
    gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {h_rows, pre_rows}, &n4, 4);
    gpu.barrier();
    for (int li = c.loop_start; li < c.loop_end; li++) encode_visit_b(li, li, -1, T);
    for (int p = 1; p < c.passes; p++) {
        MixParams mp{H, 2, 4, core, (uint32_t)TM, {(uint32_t)(c.loop_start / c.block + 1), kSlotH}};
        gpu.dispatch("ink_mix", 4, T * core, 256, {pslots.addr, msgq.addr, pmsgs.addr}, &mp, sizeof(mp));
        gpu.barrier();
        gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {pre_rows, h_rows}, &n4, 4);
        gpu.barrier();
        for (int j = 0; j < (int)core; j++) encode_visit_b(c.loop_start + j, c.layers + (p - 1) * core + j, j, T);
    }
    for (int li = c.loop_end; li < c.layers; li++) encode_visit_b(li, li, -1, T);
}

void InklingGpu::encode_visit_b(int li, int vi, int msg_layer, uint32_t T) {
    const InklingConfig &c = cfg;
    const LayerW &L = layers[li];
    VisitBufs &V = visits[vi];
    const uint32_t H = c.hidden, Q = c.heads * kHead, KV = c.kv_heads * kHead, R = c.heads * c.d_rel, S = c.heads, KC = c.conv, DY = c.kv_heads * KC;
    const uint32_t core = c.loop_end - c.loop_start, P = 2 * Q + 2 * KV + R + S + 2 * DY, TM = chunk;
    const uint64_t h_rows = pslots.addr + (uint64_t)kSlotH * TM * H * 4;
    const uint32_t nb_attn = li == 0 ? 0 : (li - 1) / c.block + 1, nb_ffn = li / c.block + 1, nq = L.full ? 3 : 1;
    for (uint32_t k = 0; feats && k < 3; k++)
        if (feat_visit[k] == vi) {
            const uint32_t n4 = T * H / 4;
            gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {h_rows, pfeat.addr + (uint64_t)k * TM * H * 4}, &n4, 4);
        }
    uint64_t in = h_rows;
    uint32_t in_tok = H;
    if (li > 0) {
        MixParams mp{H, nb_attn + 1, nq, 1, TM, {}};
        for (uint32_t b = 0; b < nb_attn; b++) mp.idx[b] = b;
        mp.idx[nb_attn] = kSlotH;
        gpu.dispatch("ink_mix", nq, T, 256, {pslots.addr, gpu.addr(*L.attn_query), pmixed.addr}, &mp, sizeof(mp));
        gpu.barrier();
        in = pmixed.addr, in_tok = nq * H;
    }
    const bool ctrl = msg_layer >= 0;
    auto control = [&](uint32_t nc, uint32_t first, uint32_t x_stride, uint64_t x, uint32_t x_tok) {
        const uint32_t rank = (uint32_t)c.gate_rank, mt = (T + 31) / 32;
        const CtrlBParams cb{H, nc, x_stride, (uint32_t)msg_layer * 4 + first, x_tok, core * 4, TM};
        auto wa = [&](uint32_t k, uint32_t part) { return gpu.addr(*L.ctrl[first + k][part]); };
        if (T <= tune.dense_gemv) {
            const CtrlParams cp{H, rank, nc, x_stride, (uint32_t)msg_layer * 4 + first, x_tok, core * 4};
            auto wc = [&](uint32_t k, uint32_t part) { return wa(std::min(k, nc - 1), part); };
            gpu.dispatch("ink_ctrl_down", (nc * rank + 7) / 8, T, 256, {wc(0, 0), wc(1, 0), wc(2, 0), x, pmsgs.addr, pz.addr}, &cp, sizeof(cp));
            gpu.barrier();
            gpu.dispatch("ink_ctrl_apply", (H + 255) / 256, nc * T, 256,
                         {wc(0, 1), wc(1, 1), wc(2, 1), wc(0, 2), wc(1, 2), wc(2, 2), x, pmsgs.addr, pz.addr, psrc.addr}, &cp, sizeof(cp));
            gpu.barrier();
            return;
        }
        auto gemm = [&](uint64_t a, uint64_t b, uint64_t out, uint32_t n, uint32_t k, uint32_t ldc) {
            const GemmF32Params gp{k, k, k, ldc};
            gpu.dispatch("ink_gemm_nt", n / 32, mt, 128, {a, b, out}, &gp, sizeof(gp));
        };
        gpu.dispatch("ink_ctrl_prep", nc, T, 256, {x, pmsgs.addr, pu.addr}, &cb, sizeof(cb));
        gpu.barrier();
        for (uint32_t k = 0; k < nc; k++) gemm(pu.addr + (uint64_t)k * TM * 2 * H * 4, wa(k, 0), pz.addr + (uint64_t)k * TM * rank * 4, rank, 2 * H, rank);
        gpu.barrier();
        for (uint32_t k = 0; k < nc; k++)
            for (uint32_t part = 1; part < 3; part++)
                gemm(pz.addr + (uint64_t)k * TM * rank * 4, wa(k, part), pfg.addr + ((uint64_t)k * TM * 2 * H + (part - 1) * H) * 4, H, rank, 2 * H);
        gpu.barrier();
        gpu.dispatch("ink_ctrl_mix", (H + 255) / 256, nc * T, 256, {x, pmsgs.addr, pfg.addr, psrc.addr}, &cb, sizeof(cb));
        gpu.barrier();
    };
    if (ctrl) {
        control(3, 0, L.full ? H : 0, in, in_tok);
        in = psrc.addr, in_tok = 3 * H;
    }
    AttnBParams ap{};
    const uint64_t n0 = gpu.addr(*L.norm[0]), ain = gpu.addr(*L.attn_in), row_bytes = (uint64_t)H / 32 * 34;
    const uint32_t nin = L.full || ctrl ? 3 : 1;
    const NormBParams np{H, nin, in_tok, c.eps};
    gpu.dispatch("ink_norm_b", nin, T, 256, {in, n0, L.full ? gpu.addr(*L.norm[1]) : n0, L.full ? gpu.addr(*L.norm[2]) : n0, pnorm.addr}, &np, sizeof(np));
    gpu.barrier();
    const bool gv = T <= tune.dense_gemv, m2d = !gv && !tune.dense_mm;
    auto to_half = [&](uint64_t x, uint64_t y, uint32_t n) {
        const uint32_t n4 = n / 4;
        gpu.dispatch("ink_to_half", (n4 + 255) / 256, 1, 256, {x, y}, &n4, 4);
        gpu.barrier();
    };
    if (m2d) to_half(pnorm.addr, pnorm_h.addr, T * nin * H);
    struct Seg {
        uint64_t w;
        uint32_t rows, input, out0;
    };
    std::vector<Seg> segs;
    if (L.full) {
        const uint32_t a = 2 * Q + R + S;
        segs = {{ain, a, 0, 0}, {gpu.addr(*L.k_in), KV + DY, 1, a}, {gpu.addr(*L.v_in), KV + DY, 2, a + KV + DY}};
        ap.off_q = 0, ap.off_gate = Q, ap.off_r = 2 * Q, ap.off_sink = 2 * Q + R, ap.off_k = a, ap.off_kd = a + KV, ap.off_v = a + KV + DY,
        ap.off_vd = a + 2 * KV + DY;
    } else {
        const uint32_t rows = 2 * Q + 2 * KV + R + S;
        if (ctrl) segs = {{ain, Q, 0, 0}, {ain + Q * row_bytes, KV, 1, Q}, {ain + (Q + KV) * row_bytes, KV, 2, Q + KV},
                          {ain + (Q + 2 * KV) * row_bytes, rows - Q - 2 * KV, 0, Q + 2 * KV}};
        else segs = {{ain, rows, 0, 0}};
        ap.off_q = 0, ap.off_k = Q, ap.off_v = Q + KV, ap.off_gate = Q + 2 * KV, ap.off_r = 2 * Q + 2 * KV, ap.off_sink = 2 * Q + 2 * KV + R;
    }
    auto q8 = [&](uint64_t w, uint64_t x, uint64_t xh, uint64_t out, const Q8MParams &mp) {
        if (m2d) gpu.dispatch("ink_q8_m2d", (mp.rows + 63) / 64, (T + 127) / 128, 128, {w, xh, out}, &mp, sizeof(mp));
        else if (gv) gpu.dispatch("ink_q8_gv", (mp.rows + 7) / 8, (T + 7) / 8, 64, {w, x, out}, &mp, sizeof(mp));
        else gpu.dispatch("ink_q8_mm", (mp.rows + 63) / 64, (T + 31) / 32, 128, {w, x, out}, &mp, sizeof(mp));
    };
    for (const Seg &sg : segs) {
        const Q8MParams mp{H, sg.rows, T, nin * H, P, sg.out0};
        q8(sg.w, pnorm.addr + (uint64_t)sg.input * H * 4, pnorm_h.addr + (uint64_t)sg.input * H * 2, pproj.addr, mp);
    }
    gpu.barrier();
    ap.hq = c.heads, ap.hkv = c.kv_heads, ap.pos0 = (uint32_t)pos, ap.T = T, ap.cap = V.cap, ap.window = c.window, ap.log = feats && T <= kSpecMax;
    ap.ext = L.full ? c.rel_extent : c.window, ap.d_rel = c.d_rel, ap.full = L.full, ap.conv = KC, ap.in_tok = P;
    ap.alpha = c.log_alpha, ap.floor_n = c.log_floor, ap.qk_clip = c.qk_clip, ap.rel_clip = c.rel_clip, ap.eps = c.eps;
    ap.conv_scale = 1.0f / std::sqrt((float)((L.full ? 2 : 1) * KC + 1)), ap.scale = 1.0f / std::sqrt((float)kHead);
    gpu.dispatch("ink_attn_prep_b", c.heads + c.kv_heads, T, kHead,
                 {pproj.addr, gpu.addr(*L.q_scale), gpu.addr(*L.rel_scale), gpu.addr(*L.k_conv), gpu.addr(*L.v_conv), V.hist[0].addr, V.hist[1].addr, pq.addr,
                  pr.addr, V.kc.addr, V.vc.addr, V.hlog[0].addr, V.hlog[1].addr},
                 &ap, sizeof(ap));
    gpu.barrier();
    gpu.dispatch("ink_attn_hist_b", (KV + 255) / 256, 1, 256, {pproj.addr, V.hist[0].addr, V.hist[1].addr, V.hlog[0].addr, V.hlog[1].addr}, &ap, sizeof(ap));
    if (T <= tune.attn_scalar)
        gpu.dispatch("ink_attn_bs", c.kv_heads, T, 128, {pq.addr, pr.addr, gpu.addr(*L.rel_proj), V.kc.addr, V.vc.addr, pproj.addr, patt.addr}, &ap, sizeof(ap));
    else
        gpu.dispatch("ink_attn_b", c.heads, (T + 31) / 32, 128, {pq.addr, pr.addr, L.rel_pad.addr, V.kc.addr, V.vc.addr, pproj.addr, patt.addr}, &ap, sizeof(ap));
    gpu.barrier();
    const float post_scale = 1.0f / std::sqrt((float)(KC + 1));
    const uint64_t ao = gpu.addr(*L.attn_out);
    const Q8MParams op{Q, H, T, Q, H, 0};
    if (m2d) to_half(patt.addr, patt_h.addr, T * Q);
    q8(ao, patt.addr, patt_h.addr, py.addr, op);
    gpu.barrier();
    ResParams rp{H, T, 0, (uint32_t)c.top_k, KC, li % c.block == 0, post_scale, feats && T <= kSpecMax};
    const uint64_t blk = pslots.addr + (uint64_t)(li / c.block) * TM * H * 4;
    gpu.dispatch("ink_res_par", (H + 255) / 256, T, 256, {py.addr, pwts.addr, gpu.addr(*L.attn_conv), V.hist[2].addr, h_rows, blk, V.hlog[2].addr}, &rp, sizeof(rp));
    gpu.barrier();
    gpu.dispatch("ink_res_hist", (H + 255) / 256, 1, 256, {py.addr, pwts.addr, V.hist[2].addr, V.hlog[2].addr}, &rp, sizeof(rp));
    MixParams mp{H, nb_ffn + 1, 1, 1, TM, {}};
    for (uint32_t b = 0; b < nb_ffn; b++) mp.idx[b] = b;
    mp.idx[nb_ffn] = kSlotH;
    gpu.dispatch("ink_mix", 1, T, 256, {pslots.addr, gpu.addr(*L.ffn_query), pmixed.addr}, &mp, sizeof(mp));
    gpu.barrier();
    uint64_t fin = pmixed.addr;
    if (ctrl) {
        control(1, 3, 0, pmixed.addr, H);
        fin = psrc.addr;
    }
    RouteParams rt{(uint32_t)c.experts, H, (uint32_t)c.top_k, c.route_scale, 1, c.eps};
    if (T <= tune.dense_gemv) {
        gpu.dispatch("moe_route", (c.experts + 7) / 8, T, 256,
                     {gpu.addr(*L.router), gpu.addr(*L.router_bias), fin, pscores.addr, pcounter.addr, pids.addr, pwts.addr, gpu.addr(*L.ffn_norm), pxn.addr},
                     &rt, sizeof(rt));
    } else {
        const NormBParams np{H, 1, H, c.eps};
        const uint64_t fw = gpu.addr(*L.ffn_norm);
        gpu.dispatch("ink_norm_b", 1, T, 256, {fin, fw, fw, fw, pxn.addr}, &np, sizeof(np));
        gpu.barrier();
        const GemmF32Params gp{H, H, H, (uint32_t)c.experts};
        gpu.dispatch("ink_gemm_nt", c.experts / 32, (T + 31) / 32, 128, {pxn.addr, gpu.addr(*L.router), pscores.addr}, &gp, sizeof(gp));
        gpu.barrier();
        gpu.dispatch("moe_topk_b", T, 1, 32, {pscores.addr, gpu.addr(*L.router_bias), pids.addr, pwts.addr}, &rt, sizeof(rt));
    }
    gpu.barrier();
    const uint32_t gp2[2] = {T * (uint32_t)c.top_k, (uint32_t)c.experts};
    gpu.dispatch("moe_group", 1, 1, 1024, {pids.addr, offs.addr, list.addr, chunks.addr}, gp2, sizeof(gp2));
    gpu.barrier();
    const uint64_t f13 = L.mx ? gpu.addr(*L.s13) : gpu.addr(*L.f13), f2 = L.mx ? gpu.addr(*L.s2) : gpu.addr(*L.f2);
    MoeParams gp{(uint32_t)c.ffn, H, (uint32_t)c.top_k, 2 * (uint32_t)c.ffn, c.gate_softcap, c.up_softcap, L.mx, 0, 0};
    MoeParams dp{H, (uint32_t)c.ffn, (uint32_t)c.top_k, H, c.gate_softcap, c.up_softcap, L.mx, 0, 0};
    if (T <= tune.expert_gemv) {
        gpu.dispatch("moe_gate_up_g", (c.ffn + 3) / 4, c.experts, 64, {gpu.addr(*L.w13), gpu.addr(*L.s13), f13, offs.addr, list.addr, pxn.addr, pact.addr}, &gp,
                     sizeof(gp));
        gpu.barrier();
        gpu.dispatch("moe_down_g", (H + 7) / 8, c.experts, 64, {gpu.addr(*L.w2), gpu.addr(*L.s2), f2, offs.addr, list.addr, pact.addr, ppart.addr}, &dp, sizeof(dp));
    } else {
        const uint32_t gh[3] = {T * (uint32_t)c.top_k, H, (uint32_t)c.top_k};
        gpu.dispatch("moe_gather_half", (H / 4 + 63) / 64, T * c.top_k, 64, {pxn.addr, list.addr, pxg.addr}, gh, sizeof(gh));
        gpu.barrier();
        const uint32_t nch = T * c.top_k / 64 + c.experts;
        gpu.dispatch("moe_gate_up_mm", 2 * c.ffn / 64, nch, 128,
                     {gpu.addr(*L.w13), gpu.addr(*L.s13), f13, offs.addr, list.addr, pxg.addr, pag.addr, chunks.addr}, &gp, sizeof(gp));
        gpu.barrier();
        gpu.dispatch("moe_down_mm", H / 64, nch, 128, {gpu.addr(*L.w2), gpu.addr(*L.s2), f2, offs.addr, list.addr, pag.addr, ppart.addr, chunks.addr}, &dp,
                     sizeof(dp));
    }
    gpu.barrier();
    ResParams fr{H, T, 1, (uint32_t)c.top_k, KC, 0, post_scale, feats && T <= kSpecMax};
    gpu.dispatch("ink_res_par", (H + 255) / 256, T, 256, {ppart.addr, pwts.addr, gpu.addr(*L.ffn_conv), V.hist[3].addr, h_rows, h_rows, V.hlog[3].addr}, &fr,
                 sizeof(fr));
    gpu.barrier();
    gpu.dispatch("ink_res_hist", (H + 255) / 256, 1, 256, {ppart.addr, pwts.addr, V.hist[3].addr, V.hlog[3].addr}, &fr, sizeof(fr));
}

void InklingGpu::encode_rows_out(uint32_t T) {
    const InklingConfig &c = cfg;
    const uint32_t H = c.hidden, nb = c.layers / c.block;
    MixParams mp{H, nb + 1, 1, 1, chunk, {}};
    for (uint32_t b = 0; b < nb; b++) mp.idx[b] = b;
    mp.idx[nb] = kSlotH;
    gpu.dispatch("ink_mix", 1, T, 256, {pslots.addr, gpu.addr(*out_query), pmixed.addr}, &mp, sizeof(mp));
    gpu.barrier();
    const NormBParams np{H, 1, H, c.eps};
    const uint64_t fn = gpu.addr(*final_norm), f3 = pfeat.addr + 3ull * chunk * H * 4;
    gpu.dispatch("ink_norm_b", 1, T, 256, {pmixed.addr, fn, fn, fn, f3}, &np, sizeof(np));
    gpu.barrier();
}

void InklingGpu::encode_verify(uint32_t T) {
    if (T < 2 || T > kSpecMax || !feats) MINF_FAIL("inkling gpu: verify of %u tokens (2..%u, features on)", T, kSpecMax);
    const InklingConfig &c = cfg;
    const uint32_t H = c.hidden, V = (uint32_t)c.vocab_unpadded;
    encode_chunk(T);
    encode_rows_out(T);
    const Q8MParams up{H, V, T, H, V, 0};
    gpu.dispatch("ink_q8_gv", (V + 7) / 8, (T + 7) / 8, 64, {gpu.addr(*unembed), pfeat.addr + 3ull * chunk * H * 4, plog.addr}, &up, sizeof(up));
    gpu.barrier();
    encode_softcap(T);
    for (uint32_t r = 0; r < T; r++) {
        const SampleParams sp{V, 1, kTopGroups, r, 0.0f, 1.0f};
        gpu.dispatch("topk_partial", kTopGroups, 1, 128, {plog.addr + (uint64_t)r * V * 4, scratch_seen.addr, top.addr + (uint64_t)r * kTopGroups * 8}, &sp,
                     sizeof(sp));
    }
    gpu.barrier();
    for (uint32_t r = 0; r < T; r++) {
        const SampleParams sp{V, 1, kTopGroups, r, 0.0f, 1.0f};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr + (uint64_t)r * kTopGroups * 8, vtok.addr, scratch_seen.addr}, &sp, sizeof(sp));
    }
}

void InklingGpu::encode_softcap(uint32_t rows) {
    const struct {
        float cap;
        uint32_t n;
    } cp{cfg.final_softcap, rows * (uint32_t)cfg.vocab_unpadded};
    gpu.dispatch("ink_softcap", (cp.n + 255) / 256, 1, 256, {plog.addr}, &cp, sizeof(cp));
    gpu.barrier();
}

void InklingGpu::encode_rollback(uint32_t keep) {
    const InklingConfig &c = cfg;
    const RollParams rp{(uint32_t)c.kv_heads * kHead, (uint32_t)c.hidden, keep, (uint32_t)c.conv - 1};
    for (VisitBufs &V : visits)
        gpu.dispatch("ink_hist_roll", (rp.h + 255) / 256, 4, 256,
                     {V.hist[0].addr, V.hist[1].addr, V.hist[2].addr, V.hist[3].addr, V.hlog[0].addr, V.hlog[1].addr, V.hlog[2].addr, V.hlog[3].addr}, &rp,
                     sizeof(rp));
    gpu.barrier();
}

template <typename F> void InklingGpu::state_segments(uint32_t n_pos, F &&f) {
    for (VisitBufs &V : visits) {
        for (GpuBuf &b : V.hist) f(b.cpu, b.bytes);
        const uint64_t n = std::min(n_pos, V.keep), lo = (n_pos - n) % V.cap, n1 = std::min<uint64_t>(n, V.cap - lo), row = kHead * 2;
        for (GpuBuf *c : {&V.kc, &V.vc})
            for (int h = 0; h < cfg.kv_heads; h++) {
                uint8_t *base = c->cpu + h * V.cap * row;
                f(base + lo * row, n1 * row);
                if (n > n1) f(base, (n - n1) * row);
            }
    }
}

void InklingGpu::snapshot(const std::vector<int32_t> &toks) {
    if (toks.size() != (size_t)pos || toks.empty()) MINF_FAIL("inkling gpu: snapshot of %zu tokens at position %d", toks.size(), pos);
    const uint64_t ident = wf.files[0]->size;
    const uint32_t hdr[5] = {0x4b49354d, (uint32_t)pos, (uint32_t)toks.size(), (uint32_t)ident, (uint32_t)(ident >> 32)};
    uint64_t bytes = sizeof(hdr) + toks.size() * 4;
    state_segments((uint32_t)pos, [&](uint8_t *, uint64_t n) { bytes += n; });
    snap.resize(bytes);
    memcpy(snap.data(), hdr, sizeof(hdr));
    memcpy(snap.data() + sizeof(hdr), toks.data(), toks.size() * 4);
    uint64_t off = sizeof(hdr) + toks.size() * 4;
    state_segments((uint32_t)pos, [&](uint8_t *p, uint64_t n) { memcpy(snap.data() + off, p, n), off += n; });
}

void InklingGpu::write_snapshot(const std::string &path) {
    if (snap.empty()) MINF_FAIL("inkling gpu: no snapshot to write");
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) MINF_FAIL("inkling gpu: cannot create %s: %s", path.c_str(), strerror(errno));
    const bool ok = fwrite(snap.data(), 1, snap.size(), f) == snap.size();
    if (fclose(f) != 0 || !ok) MINF_FAIL("inkling gpu: write %s failed", path.c_str());
    MINF_LOG("prompt cache: saved %u tokens (%.1f MB) to %s", ((const uint32_t *)snap.data())[1], snap.size() / 1e6, path.c_str());
}

uint32_t InklingGpu::load_state(const std::string &path, const std::vector<int32_t> &prompt) {
    std::vector<uint8_t> s;
    if (!read_file(path, s)) {
        MINF_LOG("prompt cache: %s not found, miss", path.c_str());
        return 0;
    }
    return restore(s, prompt, path);
}

uint32_t InklingGpu::restore(const std::vector<uint8_t> &s, const std::vector<int32_t> &prompt, const std::string &src) {
    uint32_t hdr[5];
    const uint64_t ident = wf.files[0]->size;
    if (s.size() < sizeof(hdr)) MINF_FAIL("inkling gpu: %s is not an inkling state", src.c_str());
    memcpy(hdr, s.data(), sizeof(hdr));
    if (hdr[0] != 0x4b49354d || hdr[1] != hdr[2] || hdr[1] > max_ctx || s.size() < sizeof(hdr) + (uint64_t)hdr[2] * 4)
        MINF_FAIL("inkling gpu: %s is not an inkling state for this context size", src.c_str());
    if (hdr[3] != (uint32_t)ident || hdr[4] != (uint32_t)(ident >> 32)) MINF_FAIL("inkling gpu: %s was saved for a different model file", src.c_str());
    const int32_t *toks = (const int32_t *)(s.data() + sizeof(hdr));
    if (!hdr[2] || hdr[2] > prompt.size() || !std::equal(toks, toks + hdr[2], prompt.begin())) {
        MINF_LOG("prompt cache: %s holds %u tokens that are not a prefix of the prompt, miss", src.c_str(), hdr[2]);
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    reset();
    uint64_t off = sizeof(hdr) + (uint64_t)hdr[2] * 4;
    bool ok = true;
    state_segments(hdr[1], [&](uint8_t *p, uint64_t n) {
        ok = ok && off + n <= s.size();
        if (ok) memcpy(p, s.data() + off, n), off += n;
    });
    if (!ok || off != s.size()) MINF_FAIL("inkling gpu: %s does not match this model's state layout", src.c_str());
    pos = (int)hdr[1];
    MINF_LOG("prompt cache: hit, restored %u tokens from %s in %.0f ms", hdr[1], src.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
    return hdr[1];
}
