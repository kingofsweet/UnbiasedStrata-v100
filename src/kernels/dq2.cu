#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
__device__ __forceinline__ void dq8(unsigned q, half2 s, half2 o[4]) {
    constexpr unsigned S=0x80008000u, EM=0x0E000E00u;
    unsigned v0=((q<<12)&S)|((q<<9)&EM), v1=((q<<8)&S)|((q<<5)&EM);
    unsigned v2=((q<<4)&S)|((q<<1)&EM), v3=(q&S)|((q>>3)&EM);
    o[0]=__hmul2(*reinterpret_cast<half2*>(&v0),s); o[1]=__hmul2(*reinterpret_cast<half2*>(&v1),s);
    o[2]=__hmul2(*reinterpret_cast<half2*>(&v2),s); o[3]=__hmul2(*reinterpret_cast<half2*>(&v3),s);
}
__global__ void k(unsigned q, unsigned* bits, float* vals) {
    half2 s = __halves2half2(__float2half(1.f), __float2half(1.f));
    half2 b[4]; dq8(q, s, b);
    for (int i = 0; i < 4; i++) {
        const half2 h = b[i];
        bits[i*2+0] = *(unsigned short*)&h.x; bits[i*2+1] = *(unsigned short*)&h.y;
        vals[i*2+0] = __low2float(h); vals[i*2+1] = __high2float(h);
    }
}
int main() {
    const unsigned q = 0x76543210u;
    unsigned* db; float* dv;
    cudaMalloc(&db, 8*4); cudaMalloc(&dv, 8*4);
    k<<<1,1>>>(q, db, dv); cudaDeviceSynchronize();
    unsigned bits[8]; float vals[8];
    cudaMemcpy(bits, db, 32, cudaMemcpyDeviceToHost);
    cudaMemcpy(vals, dv, 32, cudaMemcpyDeviceToHost);
    const double tab[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    std::printf("q = 0x%08x   (nibbles 0..7 = E2M1 0,0.5,1,1.5,2,3,4,6)\n", q);
    std::printf("idx |   half bits |      value | nearest E2M1 | ratio value/E2M1\n");
    for (int i = 0; i < 8; i++) {
        int best = 0; double bd = 1e30;
        for (int t = 0; t < 8; t++) { const double d = std::fabs(vals[i] - tab[t]); if (d < bd) { bd = d; best = t; } }
        std::printf(" %2d |       0x%04x | %+11.6e |           %3.1f | %+14.6e\n", i, bits[i], vals[i], tab[best], tab[best] != 0 ? vals[i]/tab[best] : 0.0);
    }
    std::printf("\n2^-14 = %+.6e   1/16384\n2^-15 = %+.6e\n2^-16 = %+.6e\n2^-17 = %+.6e\n", 1.0/16384, 1.0/32768, 1.0/65536, 1.0/131072);
}
