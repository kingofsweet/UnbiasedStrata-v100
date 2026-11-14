// dq: compare dequant8_tm on a prepacked group against ggml's own decode of the same codes.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <cmath>
namespace k = strata::kernels;
#define CK(e) do{cudaError_t r=(e);if(r){printf("CUDA %s @%d\n",cudaGetErrorString(r),__LINE__);return 1;}}while(0)
__device__ __forceinline__ void dq8(unsigned q, half2 s, half2 o[4]) {
    constexpr unsigned S=0x80008000u, EM=0x0E000E00u;
    unsigned v0=((q<<12)&S)|((q<<9)&EM), v1=((q<<8)&S)|((q<<5)&EM);
    unsigned v2=((q<<4)&S)|((q<<1)&EM), v3=(q&S)|((q>>3)&EM);
    o[0]=__hmul2(*reinterpret_cast<half2*>(&v0),s); o[1]=__hmul2(*reinterpret_cast<half2*>(&v1),s);
    o[2]=__hmul2(*reinterpret_cast<half2*>(&v2),s); o[3]=__hmul2(*reinterpret_cast<half2*>(&v3),s);
}
__device__ __forceinline__ half ue4(unsigned x){
    if(x==0u||x==0x7Fu) return __float2half(0.f);
    const unsigned e=(x>>3)&0xFu, m=x&0x7u;
    const float f = e==0 ? (float)m*(1.f/1024.f) : __uint_as_float(((e+119u)<<23)|(m<<20));
    return __float2half(f);
}
__global__ void dqk(const uint8_t* qc, const uint8_t* qs, float* out) {
    const int lane = threadIdx.x & 31;
    const unsigned q = *reinterpret_cast<const unsigned*>(qc + lane*8);
    const half sc = ue4(qs[lane]);
    half2 s2 = __halves2half2(sc, sc);
    half2 b[4];
    dq8(q, s2, b);
    for (int i=0;i<4;i++) { out[lane*8+i*2+0]=__low2float(b[i]); out[lane*8+i*2+1]=__high2float(b[i]); }
}
int main(int argc,char**argv){
    constexpr int64_t N=2560, FF=640;
    const k::NativeExpertLayout L=k::native_expert_layout(40,40,N,FF);
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<uint8_t> blob(L.bytes);
    f.read((char*)blob.data(),(std::streamsize)blob.size());
    float tail[4]; std::memcpy(tail,blob.data()+L.tail_off,sizeof tail);
    uint8_t* db; CK(cudaMalloc(&db,blob.size())); CK(cudaMemcpy(db,blob.data(),blob.size(),cudaMemcpyHostToDevice));
    void* scr=nullptr; CK(cudaMalloc(&scr,blob.size()));
    k::native_nvfp4_tc_prepack_expert(db,scr,N,FF,nullptr); CK(cudaDeviceSynchronize()); cudaFree(scr);
    // first 32 lanes of tile 0, group 0 of the gate matrix
    float* dout; CK(cudaMalloc(&dout,32*8*4));
    dqk<<<1,32>>>((uint8_t*)db, (uint8_t*)db + (size_t)FF*(N/64)*36, dout);
    CK(cudaDeviceSynchronize());
    std::vector<float> got(32*8); CK(cudaMemcpy(got.data(),dout,got.size()*4,cudaMemcpyDeviceToHost));
    // ggml's decode of the same matrix, first row, first 16 k values (k=0..15 = group 0)
    const ggml_type_traits* tt=ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> wg((size_t)FF*N);
    tt->to_float(blob.data(), wg.data(), FF*N);
    // lane l holds, per the prototype, column col = (l>>2&3)*8 + (l&3) + ((l&16)?4:0)
    std::printf("lane | col | k=0..7 decoded by kernel | ggml row col k=0..7\n");
    for (int l=0;l<4;l++){
        const int col=((l>>2)&3)*8+(l&3)+((l&16)?4:0);
        std::printf("  %2d | %3d |",l,col);
        for(int j=0;j<8;j++) std::printf(" %+9.5f",got[l*8+j]);
        std::printf("\n        ggml :");
        for(int j=0;j<8;j++) std::printf(" %+9.5f",wg[(size_t)col*N+j]);
        std::printf("\n");
    }
    std::printf("\ntail gate=%g\n",tail[0]);
}
