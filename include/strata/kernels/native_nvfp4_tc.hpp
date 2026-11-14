#pragma once
// NVFP4 tensor-core experts on Volta (sm_70).  Opt-in only (STRATA_NVFP4_TC=1): the default expert
// path keeps the dp4a Split<40> kernels.  See native_nvfp4_tc.cu for provenance.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

namespace strata::kernels {

bool native_nvfp4_tc_available(int cc);
size_t native_nvfp4_tc_prepack_bytes(int64_t nrows, int64_t K);
/// Permute one expert blob (gate, up, down, tail) into qpn2's fragment order, in place, through
/// `d_scratch` (one blob).  Pure data movement.
void native_nvfp4_tc_prepack_expert(void* d_blob, void* d_scratch, int64_t n_embd, int64_t n_ff, void* stream);
/// q8_1 activations to halves.
/// Dedicated activation buffer (q8_1 -> half), one per device, grown on demand.
void* native_nvfp4_tc_xhalf(int dev, size_t bytes);
// The halves this writes are the row's q8_1 values divided by a per-row power of two, so an activation
// past fp16's 65504 survives (dividing by 2^e is exact).  `row_scale` (one float per row, optional)
// receives 2^e; native_nvfp4_tc_run/group_gu take it back and multiply it into their epilogue.
void native_nvfp4_tc_quantize_activations(const void* x_q8_1, void* x_half, int64_t n_in, int ncols, void* stream,
                                          float* row_scale = nullptr);
/// dst[ent_dst[e]] = src[ent_tok ? ent_tok[e] : e]: the quantizer per-activation row scales to the
/// output rows the projection epilogue reads.
void native_nvfp4_tc_rs_scatter(float* dst, const float* src, const int32_t* ent_dst,
                                const int32_t* ent_tok, int n, void* stream);
/// Bounded on the call's own entries: [grp_start[0], grp_start[*n_groups]).
void native_nvfp4_tc_rs_scatter_entries(float* dst, const float* src, const int32_t* ent_dst,
                                        const int32_t* ent_tok, const int32_t* grp_start,
                                        const int32_t* n_groups, void* stream);
/// q81_to_half bounded on the call's own entries.
void native_nvfp4_tc_quantize_activations_entries(const void* x_q8_1, void* x_half, int64_t n_in,
                                                  const int32_t* grp_start, const int32_t* n_groups,
                                                  void* stream, float* row_scale = nullptr);
/// One launch over a group list.  `off` / `matrix_bytes` address the projection inside each group's blob;
/// `tail_off` / `tail_idx` pick s_gate / s_up / s_down from the blob's tail (0 = none).
void native_nvfp4_tc_run(const unsigned long long* grp_ptr, size_t off, size_t matrix_bytes, size_t tail_off,
                         int tail_idx, const void* x_half, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_tok, const int32_t* ent_dst, float* out, int64_t K, int64_t n_ff,
                         int M, int mpt, int n_dst_stride, int splitk, int grid_groups, void* stream,
                         const int32_t* ent_base = nullptr, const int32_t* ent_cnt = nullptr,
                         const int32_t* ent_tail = nullptr,
                         const float* tails = nullptr, const float* row_scale = nullptr);


/// The prefill's group entry point: a gathered group's whole gate/up stage - both projections, then
/// SwiGLU into `h` and the dequantized halves the down projection consumes.  `row0` / `nrows` bound
/// the group's rows.  Each gathered expert is split into entries of at most 8 rows (the mma tile's
/// height), so `ent_base[e]` / `ent_cnt[e]` / `ent_tail[e]` describe entry e: its first output row,
/// its row count and which gathered expert's tail block the scales come from.
void native_nvfp4_tc_group_gu(const unsigned long long* grp_ptr, size_t off, size_t matrix_bytes,
                              size_t tail_off, const void* x_half, const int32_t* grp_start,
                              const int32_t* n_groups_dev, const int32_t* ent_base, const int32_t* ent_cnt,
                              const int32_t* ent_tail, const float* tails,
                              float* gu, int gu_ld, float* h, void* x_mid,
                              int64_t K, int64_t n_ff, int M, int mpt, int splitk, int grid_groups,
                              int64_t row0, int64_t nrows, void* stream,
                              const float* row_scale = nullptr, float* mid_scale = nullptr);
/// dst[row*K+c] = src[src_row[row]*K+c] as halves: the layer activations to row order.
void native_nvfp4_tc_xhalf_scatter(half* dst, const half* src, const int32_t* src_row, int64_t rows,
                                   int64_t K, void* stream);

}  // namespace strata::kernels
