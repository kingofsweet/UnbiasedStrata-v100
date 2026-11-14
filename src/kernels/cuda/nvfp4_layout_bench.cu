// Isolate the cost of the access PATTERN, with no MMA and no dequant: read the same blob two
// ways and compare the bytes DRAM actually moves.
//
//   strided  : what qpn2_experts does today - lane l reads 8 bytes of row (tile*32 + col(l)),
//              rows rstride apart, so the 32 lanes touch 32 different rows.
//   contig   : what v100-skinny does - lane l reads 8 bytes at g*32 + l, so the 32 lanes cover
//              256 contiguous bytes.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void read_strided(const uint8_t* __restrict__ blob, size_t rstride, int G, int TN,
                             unsigned* __restrict__ sink) {
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x;
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const uint8_t* row = blob + (size_t) (tile * 32 + col) * rstride;
    unsigned acc = 0;
    for (int gk = 0; gk < G; ++gk) {
        const uint8_t* blk = row + (size_t) (gk >> 2) * 36;
        const uint8_t* qs8 = blk + 4 + (gk & 3) * 8;
        acc += *reinterpret_cast<const unsigned*>(qs8);
        acc += *reinterpret_cast<const unsigned*>(qs8 + 4);
        acc += (unsigned) __ldg((const unsigned char*) (blk + (gk & 3)));
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

__global__ void read_contig(const uint8_t* __restrict__ blob, size_t rstride, int G, int TN,
                            unsigned* __restrict__ sink) {
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x;
    // the prepacked layout: TN tiles of G*32 bytes each, lane l contiguous
    const uint8_t* base = blob + (size_t) tile * G * 32;
    unsigned acc = 0;
    for (int g = 0; g < G; ++g) {
        const uint2 q2 = *reinterpret_cast<const uint2*>(base + (size_t) g * 32 + lane * 8);
        acc += q2.x + q2.y;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

// skinny's exact shape: 256 threads (8 warps), each warp one 32-column tile, contiguous uint2.
__global__ void read_contig8w(const uint8_t* __restrict__ blob, size_t rstride, int G, int TN,
                              unsigned* __restrict__ sink) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x * 8 + warp;
    if (tile >= TN) return;
    const uint8_t* base = blob + (size_t) tile * G * 32;
    unsigned acc = 0;
    for (int g = 0; g < G; ++g) {
        const uint2 q2 = __ldcs(reinterpret_cast<const uint2*>(base + (size_t) g * 32 + lane * 8));
        acc += q2.x + q2.y;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

int main(int argc, char** argv) {
    const int64_t N = 2560, FF = 640;
    const int G = (int) (N / 16);
    const int TN = (int) (FF / 32);
    const size_t rstride = (size_t) (N / 64) * 36;
    const size_t bytes = (size_t) FF * rstride;
    const int NB = 64;                      // distinct blobs: 64 x 0.92 MB = 59 MB, far past L2
    const size_t total = bytes * NB;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    uint8_t* db = nullptr; unsigned* ds = nullptr;
    ck(cudaMalloc(&db, total), "b");
    ck(cudaMemset(db, 0x5A, total), "b0");
    ck(cudaMalloc(&ds, 4), "s");
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const dim3 grid((unsigned) TN);
    for (int mode = 0; mode < 3; ++mode) {
        auto k = mode ? read_contig : read_strided;
        auto launch = [&] {
            for (int n = 0; n < NB; ++n) {
                const uint8_t* base = db + (size_t) n * bytes;
                if (mode == 2) read_contig8w<<<dim3((unsigned) ((TN + 7) / 8)), 256>>>(base, rstride, G, TN, ds);
                else if (mode == 1) read_contig<<<grid, 32>>>(base, rstride, G, TN, ds);
                else read_strided<<<grid, 32>>>(base, rstride, G, TN, ds);
            }
        };
        (void) k;
        launch(); ck(cudaDeviceSynchronize(), "warm");
        ck(cudaEventRecord(a), "a");
        for (int i = 0; i < reps; ++i) launch();
        ck(cudaEventRecord(b), "b");
        ck(cudaDeviceSynchronize(), "sync");
        float ms = 0; ck(cudaEventElapsedTime(&ms, a, b), "t");
        std::printf("%-8s : %8.3f ms  %8.1f GB/s of weights (%zu B per pass, %d blobs)\n",
                    mode == 2 ? "contig8w" : mode ? "contig" : "strided", ms / reps, (double) total * reps / (ms * 1e6), total, NB);
    }
    return 0;
}
