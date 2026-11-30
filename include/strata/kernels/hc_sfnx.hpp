#pragma once
// STRATA_HC_SFNX=1 (with STRATA_HC_Q8=1): sFNX's one-launch hyper-connection read (src/kernels/cuda/hc_sfnx.cu).
#include <cstdint>
#include <string>
namespace strata::kernels {
struct FusedGrArgs;
bool hc_sfnx_enabled();
/// In place: a Q8_0 matrix (n_blocks * 34 bytes) -> n_blocks * 32 int8 codes then n_blocks fp16 scales (same bytes).
bool hc_sfnx_convert(void* q8_0, int64_t n_blocks, std::string& err);
/// Once, after the conversions: every card's barrier counter and grid.
bool hc_sfnx_prepare(std::string& err);
/// The read for n_tok tokens whose buffers are contiguous; scratch: at least n_tok * hc * n_embd floats.
// v100opt P13: returns true when the read also wrote mixed's q8_1 image (STRATA_HC_SFNX_QFUSE=1).
bool hc_sfnx_read(const FusedGrArgs* a, int n_tok, float* scratch, void* stream);
/// Barrier-free split sFNX read (full 80-SM grid, 2 launches for T<=3, 3 for T>3, no grid barrier): safe to run
/// concurrently with another stream on the same GPU (e.g. MTP beside Stage 1 on CUDA1).  Also writes a[t].q8_mixed
/// when non-null and contiguous (returns true when written).
bool hc_sfnx_read_split(const FusedGrArgs* a, int n_tok, float* scratch, void* stream);
/// v100opt A (tests): force the split form (no grid barrier) on card dev
void hc_sfnx_set_split(int dev, bool on);
}
