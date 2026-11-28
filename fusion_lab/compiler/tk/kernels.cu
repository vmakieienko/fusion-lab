// ThunderKittens kernels for the own compiler's TK backend (Stage 7, Hopper / sm_90a).
//
// Two kernel families, written against ThunderKittens (pinned in scripts/7_thunderkittens/build_tk.py):
//
//   GEMM  C[M,N] = epilogue(A[M,K] . B), bf16 in and out, fp32 accumulation on wgmma.
//         B is [K,N] row-major (TRANS_B = false) or [N,K] row-major (TRANS_B = true, an
//         nn.Linear weight). Epilogue in registers, before the single rounding to bf16:
//         none | + bias | + bias, tanh-GELU | + bias, erf-GELU.
//         Based on TK's kernels/flux/flux_gelu.cu: producer/consumer warpgroups, TMA loads into a
//         4-stage shared-memory ring, 128 x BLOCK_N output tile per CTA (two consumer warpgroups
//         of 64 rows each), BLOCK_K = 64. Requires M % 128, N % BLOCK_N, K % 64 == 0.
//
//   Attention forward, head dim 64, causal or not, grouped-query (H query heads, H / hr key/value
//         heads), softmax scale given. Based on TK's kernels/attention/mha_h100/mha_h100.cu (the
//         forward kernel; no logsumexp output): 3 consumer warpgroups x 64 query rows per CTA,
//         128-row key/value tiles through a 4-stage TMA ring, online softmax in registers.
//         Every tensor is addressed as a 4-D TK global layout (1, depth, T, ld) with the head and
//         batch mapped onto depth or a column tile, so q, k, v can be read in place from packed
//         or head-major buffers and the output written as [B, T, H*64] (what the output
//         projection reads). Requires T % 128 == 0.
//
// Host API (extern "C", loaded with ctypes by fusion_lab/compiler/tk/__init__.py): a *plan*
// holds the TMA descriptors and launch configuration for fixed pointers and shapes, built once
// per compiled step; launching a plan is one kernel launch on the given stream.
//
// Only the CUDA driver (libcuda) is needed at run time: the CUDA runtime is linked statically.

#include "kittens.cuh"
#include "prototype.cuh"

#include <cstdio>
#include <string>

using namespace kittens;
using namespace kittens::prototype;
using namespace kittens::prototype::lcf;

enum Epilogue { EPI_NONE = 0, EPI_BIAS = 1, EPI_BIAS_GELU_TANH = 2, EPI_BIAS_GELU_ERF = 3 };

// ---------------------------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------------------------

__device__ static inline float tk_tanh(float x) {
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template<int EPI> __device__ static inline float epilogue(float f) {
    if constexpr (EPI == EPI_BIAS_GELU_TANH) return f * 0.5f * (1.0f + tk_tanh(f * 0.7978845608f * (1.f + 0.044715f * f * f)));
    else if constexpr (EPI == EPI_BIAS_GELU_ERF) return f * 0.5f * (1.0f + erff(f * 0.7071067812f));
    else return f;
}

// Accumulator initialized to the bias (the wgmmas then accumulate onto it). Register layout of
// a 16 x 16 fp32 base tile: data[0] / data[1] hold columns 2*(lane%4) + {0, 1} of rows lane/4
// and lane/4 + 8; data[2] / data[3] the same columns + 8. (From TK's flux_gelu.cu.)
template<ducks::sv::all SV> __device__ static inline void init_bias(rt_fl<16, SV::length> &acc, const SV &bias) {
    #pragma unroll
    for (int i = 0; i < SV::tiles; i++) {
        float2 t1 = __bfloat1622float2(*(bf16_2 *)&bias.data[16 * i + 0 + 2 * (laneid() % 4)]);
        float2 t2 = __bfloat1622float2(*(bf16_2 *)&bias.data[16 * i + 8 + 2 * (laneid() % 4)]);
        acc.tiles[0][i].data[0] = t1; acc.tiles[0][i].data[1] = t1;
        acc.tiles[0][i].data[2] = t2; acc.tiles[0][i].data[3] = t2;
    }
}

template<int BLOCK_N, bool TRANS_B>
struct gemm_layout {
    using a_tile   = st_bf<64, 64>;
    using b_tile   = std::conditional_t<TRANS_B, st_bf<BLOCK_N, 64>, st_bf<64, BLOCK_N>>;
    using c_tile   = st_bf<64, BLOCK_N>;
    using bias_vec = sv_bf<BLOCK_N>;
    using a_gl     = gl<bf16, 1, 1, -1, -1, a_tile>;
    using b_gl     = gl<bf16, 1, 1, -1, -1, b_tile>;
    using bias_gl  = gl<bf16, 1, 1, 1, -1, bias_vec>;
    using c_gl     = gl<bf16, 1, 1, -1, -1, c_tile>;
    struct globals        { a_gl a; b_gl b; bias_gl bias; c_gl c; };
    struct input_block    { a_tile a[2]; b_tile b; };
    struct scratch_block  { bias_vec bias; };
    struct consumer_state { rt_fl<16, BLOCK_N> acc; };
    struct finish_block   { c_tile c[2]; };
};

template<int BLOCK_N, bool TRANS_B, int EPI>
struct gemm_template {
    using layout = gemm_layout<BLOCK_N, TRANS_B>;
    static constexpr int NUM_CONSUMER_WARPS = 8, NUM_CONSUMER_WARPGROUPS = 2;
    __device__ static inline void common_setup(common_setup_args<layout> args) {
        if (args.task_iter == 0) args.num_iters = args.globals.a.cols() / 64;
        else args.num_iters = -1;
    }
    struct producer {
        __device__ static void setup(producer_setup_args<layout> args) { warpgroup::producer_registers(); }
        __device__ static void load(producer_load_args<layout> args) {
            if (warpgroup::laneid() == 0) {
                tma::expect_bytes(args.inputs_arrived, sizeof(typename layout::input_block));
                for (int i = 0; i < NUM_CONSUMER_WARPGROUPS; i++)
                    tma::load_async(args.input.a[i], args.globals.a, {(int)blockIdx.x * NUM_CONSUMER_WARPGROUPS + i, args.iter},
                                    args.inputs_arrived);
                if constexpr (TRANS_B)
                    tma::load_async(args.input.b, args.globals.b, {(int)blockIdx.y, args.iter}, args.inputs_arrived);
                else
                    tma::load_async(args.input.b, args.globals.b, {args.iter, (int)blockIdx.y}, args.inputs_arrived);
                if (laneid() == 0) arrive(args.inputs_arrived, 3);
            }
        }
    };
    struct consumer {
        __device__ static void setup(consumer_setup_args<layout> args) {
            warpgroup::consumer_registers<NUM_CONSUMER_WARPGROUPS>();
            if constexpr (EPI != EPI_NONE) {
                group<NUM_CONSUMER_WARPS>::load(args.scratch.bias, args.globals.bias, {(int)blockIdx.y});
                group<NUM_CONSUMER_WARPS>::sync(0);
                init_bias(args.state.acc, args.scratch.bias);
            } else {
                warp::zero(args.state.acc);
            }
        }
        __device__ static void compute(consumer_compute_args<layout> args) {
            if constexpr (TRANS_B) warpgroup::mma_ABt(args.state.acc, args.input.a[warpgroup::groupid()], args.input.b);
            else                   warpgroup::mma_AB (args.state.acc, args.input.a[warpgroup::groupid()], args.input.b);
            warpgroup::mma_async_wait();
            if (laneid() == 0) arrive(args.inputs_finished);
        }
        __device__ static void finish(consumer_finish_args<layout> args) {
            warpgroup::mma_async_wait();
            if constexpr (EPI == EPI_BIAS_GELU_TANH || EPI == EPI_BIAS_GELU_ERF) {
                #pragma unroll
                for (int i = 0; i < args.state.acc.width; i++) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        args.state.acc.tiles[0][i].data[j].x = epilogue<EPI>(args.state.acc.tiles[0][i].data[j].x);
                        args.state.acc.tiles[0][i].data[j].y = epilogue<EPI>(args.state.acc.tiles[0][i].data[j].y);
                    }
                }
            }
            warpgroup::store(args.finish.c[warpgroup::groupid()], args.state.acc);
            warpgroup::sync(warpgroup::groupid());
            if (warpgroup::laneid() == 0) {
                tma::store_async(args.globals.c, args.finish.c[warpgroup::groupid()],
                                 {(int)blockIdx.x * NUM_CONSUMER_WARPGROUPS + warpgroup::groupid(), (int)blockIdx.y});
                tma::store_async_read_wait();
            }
            if (laneid() == 0) arrive(args.finish_finished);
        }
    };
};

// ---------------------------------------------------------------------------------------------
// Attention forward
// ---------------------------------------------------------------------------------------------

constexpr int ATT_CONSUMER_WARPGROUPS = 3;
constexpr int ATT_WARPGROUPS = ATT_CONSUMER_WARPGROUPS + 1;
constexpr int ATT_WORKERS = ATT_WARPGROUPS * kittens::WARPGROUP_WARPS;
constexpr int ATT_QO_ROWS = 64, ATT_KV_ROWS = 128, ATT_D = 64, ATT_STAGES = 4;

struct att_globals {
    using q_tile = st_bf<ATT_QO_ROWS, ATT_D>;
    using k_tile = st_bf<ATT_KV_ROWS, ATT_D>;
    using v_tile = st_bf<ATT_KV_ROWS, ATT_D>;
    using o_tile = st_bf<ATT_QO_ROWS, ATT_D>;
    using q_gl = gl<bf16, -1, -1, -1, -1, q_tile>;
    using k_gl = gl<bf16, -1, -1, -1, -1, k_tile>;
    using v_gl = gl<bf16, -1, -1, -1, -1, v_tile>;
    using o_gl = gl<bf16, -1, -1, -1, -1, o_tile>;
    q_gl q; k_gl k; v_gl v; o_gl o;
    int T;          // sequence length (rows of every layout)
    int hr;         // query heads per key/value head
    float scale_log2;
    // Per tensor: depth index = b * db + head * dh, column tile = head * ch (q, k, v, o).
    int db[4], dh[4], ch[4];
};

template<bool CAUSAL>
__global__ __launch_bounds__(ATT_WORKERS * kittens::WARP_THREADS, 1)
void attention_fwd(const __grid_constant__ att_globals g) {
    using q_tile = att_globals::q_tile; using k_tile = att_globals::k_tile;
    using v_tile = att_globals::v_tile; using o_tile = att_globals::o_tile;
    extern __shared__ int __shm[];
    tma_swizzle_allocator al((int *)&__shm[0]);
    const int warpid = kittens::warpid(), warpgroupid = warpid / kittens::WARPGROUP_WARPS;

    q_tile (&q_smem)[ATT_CONSUMER_WARPGROUPS] = al.allocate<q_tile, ATT_CONSUMER_WARPGROUPS>();
    k_tile (&k_smem)[ATT_STAGES] = al.allocate<k_tile, ATT_STAGES>();
    v_tile (&v_smem)[ATT_STAGES] = al.allocate<v_tile, ATT_STAGES>();
    auto (*o_smem) = reinterpret_cast<o_tile(*)>(q_smem);

    const int b = blockIdx.z, h = blockIdx.y, hk = h / g.hr;
    const int qd = b * g.db[0] + h * g.dh[0], qc = h * g.ch[0];
    const int kd = b * g.db[1] + hk * g.dh[1], kc = hk * g.ch[1];
    const int vd = b * g.db[2] + hk * g.dh[2], vc = hk * g.ch[2];
    const int od = b * g.db[3] + h * g.dh[3], oc = h * g.ch[3];
    const int kv_blocks = g.T / ATT_KV_ROWS;
    const int seq_idx = blockIdx.x * ATT_CONSUMER_WARPGROUPS;      // first 64-row query tile of this CTA
    // Last key/value tile any query row of this CTA attends to.
    const int last = CAUSAL ? min(kv_blocks - 1, ((seq_idx + ATT_CONSUMER_WARPGROUPS) * ATT_QO_ROWS - 1) / ATT_KV_ROWS)
                            : kv_blocks - 1;

    __shared__ kittens::semaphore q_arrived, k_arrived[ATT_STAGES], v_arrived[ATT_STAGES], compute_done[ATT_STAGES];
    if (threadIdx.x == 0) {
        init_semaphore(q_arrived, 0, 1);
        for (int j = 0; j < ATT_STAGES; j++) {
            init_semaphore(k_arrived[j], 0, 1);
            init_semaphore(v_arrived[j], 0, 1);
            init_semaphore(compute_done[j], ATT_CONSUMER_WARPGROUPS, 0);
        }
        tma::expect_bytes(q_arrived, sizeof(q_smem));
        for (int wg = 0; wg < ATT_CONSUMER_WARPGROUPS; wg++) {
            coord<q_tile> idx = {0, qd, seq_idx + wg, qc};          // rows past T: TMA fills zeros
            tma::load_async(q_smem[wg], g.q, idx, q_arrived);
        }
        const int pre = min(ATT_STAGES - 1, last + 1);
        for (int j = 0; j < pre; j++) {
            tma::expect_bytes(k_arrived[j], sizeof(k_tile));
            tma::load_async(k_smem[j], g.k, coord<k_tile>{0, kd, j, kc}, k_arrived[j]);
            tma::expect_bytes(v_arrived[j], sizeof(v_tile));
            tma::load_async(v_smem[j], g.v, coord<v_tile>{0, vd, j, vc}, v_arrived[j]);
        }
    }
    __syncthreads();

    if (warpgroupid == ATT_WARPGROUPS - 1) {                        // producer
        warpgroup::decrease_registers<32>();
        if (warpid == ATT_WORKERS - 4) {
            for (int kv = ATT_STAGES - 2; kv <= last - 1; kv++) {
                const int s = (kv + 1) % ATT_STAGES;
                warp::tma::expect_bytes(k_arrived[s], sizeof(k_tile));
                warp::tma::load_async(k_smem[s], g.k, coord<k_tile>{0, kd, kv + 1, kc}, k_arrived[s]);
                warp::tma::expect_bytes(v_arrived[s], sizeof(v_tile));
                warp::tma::load_async(v_smem[s], g.v, coord<v_tile>{0, vd, kv + 1, vc}, v_arrived[s]);
                wait(compute_done[kv % ATT_STAGES], (kv / ATT_STAGES) % 2);
            }
        }
    } else {                                                        // consumers
        warpgroup::increase_registers<160>();
        rt_fl<16, ATT_KV_ROWS> att;
        rt_bf<16, ATT_KV_ROWS> att_mma;
        rt_fl<16, ATT_D> o_reg;
        col_vec<rt_fl<16, ATT_KV_ROWS>> max_vec, norm_vec, max_last_scaled, max_scaled;
        warp::neg_infty(max_vec);
        warp::zero(norm_vec);
        warp::zero(o_reg);
        const int q_blk = seq_idx * (ATT_QO_ROWS / 16) + warpid;     // this warp's 16-row block
        wait(q_arrived, 0);
        for (int kv = 0; kv <= last; kv++) {
            const int s = kv % ATT_STAGES;
            wait(k_arrived[s], (kv / ATT_STAGES) % 2);
            warpgroup::mm_ABt(att, q_smem[warpgroupid], k_smem[s]);
            warp::copy(max_last_scaled, max_vec);
            warp::mul(max_last_scaled, max_last_scaled, g.scale_log2);
            warpgroup::mma_async_wait();
            if constexpr (CAUSAL) {
                if (kv * (ATT_KV_ROWS / 16) + (ATT_KV_ROWS / 16 - 1) > q_blk) {    // tile reaches past the diagonal
                    #pragma unroll
                    for (int j = 0; j < ATT_KV_ROWS / 16; j++) {
                        const int k_blk = kv * (ATT_KV_ROWS / 16) + j;
                        auto &sub = reinterpret_cast<rt_fl<16, 16> &>(att.tiles[0][j]);
                        if (k_blk > q_blk) warp::neg_infty(sub);
                        else if (k_blk == q_blk) warp::make_causal(sub, sub, kittens::base_types::constants<float>::neg_infty());
                        __syncwarp();
                    }
                }
            }
            warp::row_max(max_vec, att, max_vec);
            warp::mul(att, att, g.scale_log2);
            warp::mul(max_scaled, max_vec, g.scale_log2);
            warp::sub_row(att, att, max_scaled);
            warp::exp2(att, att);
            warp::sub(max_last_scaled, max_last_scaled, max_scaled);
            warp::exp2(max_last_scaled, max_last_scaled);
            warp::mul(norm_vec, norm_vec, max_last_scaled);
            warp::row_sum(norm_vec, att, norm_vec);
            warp::add(att, att, 0.f);
            warp::copy(att_mma, att);
            warp::mul_row(o_reg, o_reg, max_last_scaled);
            wait(v_arrived[s], (kv / ATT_STAGES) % 2);
            warpgroup::mma_AB(o_reg, att_mma, v_smem[s]);
            warpgroup::mma_async_wait();
            if (warpgroup::laneid() == 0) arrive(compute_done[s], 1);
        }
        warp::div_row(o_reg, o_reg, norm_vec);
        warpgroup::store(o_smem[warpgroupid], o_reg);
        warpgroup::sync(warpgroupid + 4);
        if (warpid % 4 == 0) {
            coord<o_tile> idx = {0, od, seq_idx + warpgroupid, oc};  // rows past T are clipped
            warp::tma::store_async(g.o, o_smem[warpgroupid], idx);
        }
        warp::tma::store_async_wait();
    }
}

// ---------------------------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------------------------

namespace {

thread_local std::string last_error;

int fail(int code, const std::string &msg) { last_error = msg; return code; }

struct Plan {
    void (*launch)(const Plan *, cudaStream_t);
    void (*destroy)(Plan *);
    void *globals;
    dim3 grid, block;
    int smem;
};

template<typename G> void destroy_globals(Plan *p) { delete reinterpret_cast<G *>(p->globals); }

template<typename T> void launch_gemm(const Plan *p, cudaStream_t s) {
    prototype::lcf::kernel<T><<<p->grid, p->block, p->smem, s>>>(*reinterpret_cast<const typename T::layout::globals *>(p->globals));
}

template<int BN, bool TB, int EPI>
int make_gemm(Plan **out, const bf16 *A, const bf16 *B, const bf16 *bias, bf16 *C, int M, int N, int K) {
    using T = gemm_template<BN, TB, EPI>;
    using L = typename T::layout;
    static bool attribute_set = false;
    const int smem = kittens::MAX_SHARED_MEMORY - 1024;
    if (!attribute_set) {
        cudaError_t e = cudaFuncSetAttribute(prototype::lcf::kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return fail(2, std::string("cudaFuncSetAttribute: ") + cudaGetErrorString(e));
        attribute_set = true;
    }
    // Without a bias, the bias layout still needs a valid address for its descriptor.
    const bf16 *bias_ptr = bias ? bias : C;
    auto *g = new typename L::globals{
        typename L::a_gl{(bf16 *)A, nullptr, nullptr, (size_t)M, (size_t)K},
        typename L::b_gl{(bf16 *)B, nullptr, nullptr, (size_t)(TB ? N : K), (size_t)(TB ? K : N)},
        typename L::bias_gl{(bf16 *)bias_ptr, nullptr, nullptr, nullptr, (size_t)N},
        typename L::c_gl{C, nullptr, nullptr, (size_t)M, (size_t)N}};
    *out = new Plan{launch_gemm<T>, destroy_globals<typename L::globals>, g,
                    dim3(M / (64 * T::NUM_CONSUMER_WARPGROUPS), N / BN), dim3(prototype::detail::NUM_THREADS_v<T>), smem};
    return 0;
}

template<int BN, bool TB>
int make_gemm_epi(Plan **out, const bf16 *A, const bf16 *B, const bf16 *bias, bf16 *C, int M, int N, int K, int epi) {
    switch (epi) {
        case EPI_NONE:           return make_gemm<BN, TB, EPI_NONE>(out, A, B, bias, C, M, N, K);
        case EPI_BIAS:           return make_gemm<BN, TB, EPI_BIAS>(out, A, B, bias, C, M, N, K);
        case EPI_BIAS_GELU_TANH: return make_gemm<BN, TB, EPI_BIAS_GELU_TANH>(out, A, B, bias, C, M, N, K);
        case EPI_BIAS_GELU_ERF:  return make_gemm<BN, TB, EPI_BIAS_GELU_ERF>(out, A, B, bias, C, M, N, K);
    }
    return fail(1, "unknown epilogue");
}

template<bool CAUSAL> void launch_attention(const Plan *p, cudaStream_t s) {
    attention_fwd<CAUSAL><<<p->grid, p->block, p->smem, s>>>(*reinterpret_cast<const att_globals *>(p->globals));
}

}  // namespace

extern "C" {

const char *fl_tk_last_error() { return last_error.c_str(); }

int fl_tk_cuda_version() { return CUDART_VERSION; }

// block_n: 64, 128 or 192 (columns of C per CTA); epi: Epilogue. Returns 0, 1 (unsupported), 2 (CUDA error).
int fl_tk_gemm_plan(void **plan, const void *A, const void *B, const void *bias, void *C,
                    int M, int N, int K, int trans_b, int epi, int block_n) {
    if (M % 128 || K % 64 || N % block_n) return fail(1, "shape not tiled: need M % 128, K % 64, N % block_n == 0");
    if ((epi != EPI_NONE) != (bias != nullptr)) return fail(1, "epilogue and bias disagree");
    for (const void *p : {A, B, (const void *)C}) if ((uintptr_t)p % 16) return fail(1, "pointer not 16-byte aligned");
    if (bias && (uintptr_t)bias % 16) return fail(1, "bias not 16-byte aligned");
    Plan *p = nullptr;
    const bf16 *a = (const bf16 *)A, *b = (const bf16 *)B, *bi = (const bf16 *)bias;
    bf16 *c = (bf16 *)C;
    int r;
    switch (block_n * 2 + (trans_b ? 1 : 0)) {
        case 128: r = make_gemm_epi< 64, false>(&p, a, b, bi, c, M, N, K, epi); break;
        case 129: r = make_gemm_epi< 64, true >(&p, a, b, bi, c, M, N, K, epi); break;
        case 256: r = make_gemm_epi<128, false>(&p, a, b, bi, c, M, N, K, epi); break;
        case 257: r = make_gemm_epi<128, true >(&p, a, b, bi, c, M, N, K, epi); break;
        case 384: r = make_gemm_epi<192, false>(&p, a, b, bi, c, M, N, K, epi); break;
        case 385: r = make_gemm_epi<192, true >(&p, a, b, bi, c, M, N, K, epi); break;
        default: return fail(1, "block_n must be 64, 128 or 192");
    }
    if (r == 0) *plan = p;
    return r;
}

// layout: per tensor (q, k, v, o) 5 ints: depth, ld (row stride in elements), db, dh, ch; the
// tensor is the TK layout (1, depth, T, ld) at ptr, element (b, head, t, d) at depth index
// b*db + head*dh, row t, column head*ch*64 + d. o is written in place.
int fl_tk_attention_plan(void **plan, const void *q, const void *k, const void *v, void *o,
                         int B, int H, int HKV, int T, int causal, float scale, const int *layout) {
    if (T % ATT_KV_ROWS) return fail(1, "T must be a multiple of 128");
    if (HKV <= 0 || H % HKV) return fail(1, "query heads must be a multiple of key/value heads");
    for (const void *p : {q, k, v, (const void *)o}) if ((uintptr_t)p % 16) return fail(1, "pointer not 16-byte aligned");
    for (int t = 0; t < 4; t++) if ((layout[5 * t + 1] * 2) % 16) return fail(1, "row stride not a multiple of 16 bytes");
    static bool attribute_set[2] = {false, false};
    const int smem = kittens::MAX_SHARED_MEMORY - 1024;
    if (!attribute_set[causal ? 1 : 0]) {
        cudaError_t e = causal ? cudaFuncSetAttribute(attention_fwd<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)
                               : cudaFuncSetAttribute(attention_fwd<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return fail(2, std::string("cudaFuncSetAttribute: ") + cudaGetErrorString(e));
        attribute_set[causal ? 1 : 0] = true;
    }
    const int *L = layout;
    auto *g = new att_globals{
        att_globals::q_gl{(bf16 *)q, 1ul, (size_t)L[0], (size_t)T, (size_t)L[1]},
        att_globals::k_gl{(bf16 *)k, 1ul, (size_t)L[5], (size_t)T, (size_t)L[6]},
        att_globals::v_gl{(bf16 *)v, 1ul, (size_t)L[10], (size_t)T, (size_t)L[11]},
        att_globals::o_gl{(bf16 *)o, 1ul, (size_t)L[15], (size_t)T, (size_t)L[16]},
        T, H / HKV, scale * 1.44269504089f,
        {L[2], L[7], L[12], L[17]}, {L[3], L[8], L[13], L[18]}, {L[4], L[9], L[14], L[19]}};
    const int rows_per_cta = ATT_CONSUMER_WARPGROUPS * ATT_QO_ROWS;
    *plan = new Plan{causal ? launch_attention<true> : launch_attention<false>, destroy_globals<att_globals>, g,
                     dim3((T + rows_per_cta - 1) / rows_per_cta, H, B), dim3(ATT_WORKERS * kittens::WARP_THREADS), smem};
    return 0;
}

int fl_tk_launch(void *plan, void *stream) {
    const Plan *p = (const Plan *)plan;
    p->launch(p, (cudaStream_t)stream);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(2, std::string("launch: ") + cudaGetErrorString(e));
}

void fl_tk_free(void *plan) {
    Plan *p = (Plan *)plan;
    if (!p) return;
    p->destroy(p);
    delete p;
}

}  // extern "C"
