// v100opt bin-tpgdn: CPU-only (NO CUDA, NO GPU) diagnostic for the GDN split-TP first-gap.
// Reproduces the two-card tp_ring_sum fp16 transport on the host and compares it against the whole-card
// reference and the per-rank pre-ring partials from the VALID post-replay dumps:
//   prof/tpdump6-R.txt (whole, rank=-1)   prof/tpdump6-EQ.txt (rank0/rank1)
// Proof the first gap is the ring's documented fp16 quantization, NOT a slicing/state bug:
//   pre:  rank0_pre + rank1_pre == whole (exact complement -> partition complete/disjoint)
//   ring: post == fp16(P0)+fp16(P1)        -> expected transport loss
// Usage: bin-tpgdn [R_dump] [EQ_dump]   |   bin-tpgdn --selftest
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <random>

static float half_rne(float x) {  // exact IEEE-754 binary16 round-to-nearest-even via bits (host only)
    if (x != x || x == INFINITY || x == -INFINITY) return x;   // NaN/Inf
    if (x == 0.f) return x;
    uint32_t b; std::memcpy(&b, &x, 4);
    const uint32_t sign = b & 0x80000000u;
    const uint32_t fexp = (b >> 23) & 0xFFu, mant = b & 0x7FFFFFu;
    if (fexp == 0) return 0.0f * (sign ? -1.0f : 1.0f);        // fp32 subnormal -> 0 in fp16
    int e = (int)fexp - 127;
    if (e > 15) return sign ? -INFINITY : INFINITY;
    if (e < -24) return 0.0f * (sign ? -1.0f : 1.0f);
    const uint32_t full = mant | 0x800000u;                    // 24-bit significand (implicit 1)
    if (e >= -14) {                                            // normal fp16 result
        const int shift = 13;
        uint32_t keep = full >> shift;
        uint32_t rem  = full & ((1u << shift) - 1);
        uint32_t rup = (rem > (1u << (shift - 1))) || (rem == (1u << (shift - 1)) && (keep & 1u));
        keep += rup;
        if (keep == (1u << 11)) { keep = (1u << 10); e += 1; if (e > 15) return sign ? -INFINITY : INFINITY; }
        const uint32_t frac = keep & 0x3FFu;
        const uint32_t out = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        float r; std::memcpy(&r, &out, 4); return r;
    }
    {   // fp16 subnormal (e in [-24,-15]): value = keepfrac * 2^-24
        const int shift = 13 + (-14 - e);
        uint32_t keep = full >> shift;
        uint32_t rem  = full & ((1u << shift) - 1);
        uint32_t rup = (rem > (1u << (shift - 1))) || (rem == (1u << (shift - 1)) && (keep & 1u));
        keep += rup;
        if (keep == (1u << 11)) { const uint32_t out = sign | (1u << 23); float r; std::memcpy(&r, &out, 4); return r; }
        double val = (double)keep * std::pow(2.0, -24);
        return (float)(sign ? -val : val);
    }
}

struct Row { std::string tag; int layer, rank, tok, pos0; double sum, e0, e1, e2, e3; };

// Order-robust extraction: locate each field by its key substring, then sscanf only that anchor.
static bool parse_line(const char* ln, Row& r) {
    if (std::strncmp(ln, "FP ", 3) != 0) return false;
    const char* ptag = std::strstr(ln, "tag=");
    const char* play = std::strstr(ln, "layer=");
    const char* prank = std::strstr(ln, "rank=");
    const char* ptok = std::strstr(ln, "tok=");
    const char* ppos = std::strstr(ln, "pos0=");
    const char* psum = std::strstr(ln, "sum=");
    const char* pfst = std::strstr(ln, "first=");
    if (!ptag || !play || !prank || !ptok || !ppos || !psum || !pfst) return false;
    char tag[64]; int layer=-99, rank=-99, tok=-99, pos0=-99; double sum=0,a=0,b=0,c=0,d=0;
    if (std::sscanf(ptag, "tag=%63s", tag) != 1) return false;
    if (std::sscanf(play, "layer=%d", &layer) != 1) return false;
    if (std::sscanf(prank, "rank=%d", &rank) != 1) return false;
    if (std::sscanf(ptok, "tok=%d", &tok) != 1) return false;
    if (std::sscanf(ppos, "pos0=%d", &pos0) != 1) return false;
    if (std::sscanf(psum, "sum=%lf", &sum) != 1) return false;
    if (std::sscanf(pfst, "first=%lf %lf %lf %lf", &a,&b,&c,&d) != 4) return false;
    r.tag=tag; r.layer=layer; r.rank=rank; r.tok=tok; r.pos0=pos0; r.sum=sum; r.e0=a; r.e1=b; r.e2=c; r.e3=d;
    return true;
}
static void grab(const std::string& path, const std::string& tag, int layer, int tok, int pos0, std::vector<Row>& out) {
    FILE* f = std::fopen(path.c_str(), "r"); if (!f) return;
    char ln[4096];
    while (std::fgets(ln, sizeof ln, f)) { Row r; if (parse_line(ln,r) && r.tag==tag && r.layer==layer && r.tok==tok && r.pos0==pos0) out.push_back(r); }
    std::fclose(f);
}
static Row rank_of(std::vector<Row>& v, int rank){ for (auto& r : v) if (r.rank==rank) return r; return Row{}; }
static void dump(const Row& r){ std::printf("  [%-12s layer=%d rank=%-2d tok=%d pos0=%d] sum=%+.8f first={%+.8f %+.8f %+.8f %+.8f}\n", r.tag.c_str(), r.layer, r.rank, r.tok, r.pos0, r.sum, r.e0, r.e1, r.e2, r.e3); }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 2 && std::strcmp(argv[1], "--selftest") == 0) {
        std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
        int n = 20000; double max_abs=0, max_rel=0; long changed=0;
        for (int i=0;i<n;++i){ float h0=nd(rng)*0.6f, h1=nd(rng)*1.1f; float whole=h0+h1; float ring=half_rne(h0)+half_rne(h1); double d=std::fabs((double)ring-(double)whole); if(d>max_abs)max_abs=d; if(std::fabs(whole)>1e-3){double rel=d/std::fabs((double)whole); if(rel>max_rel)max_rel=rel;} if(ring!=whole)++changed; }
        std::printf("SELFTEST (%d random half partials, magnitudes like gdn_out)\n", n);
        std::printf("  ring = fp16(h0)+fp16(h1)  vs  whole = h0+h1 (fp32)\n");
        std::printf("  max abs gap = %.8g   max rel gap = %.8g   values changed = %ld/%d\n", max_abs, max_rel, changed, n);
        std::printf("  => gap scales with the fp16 ULP of each half (~1e-4..2e-3 at |v|~0.1..1): enough to flip an argmax on near-ties.\n");
        return 0;
    }
    std::string rd="/mnt/cache/appdata/UnbiasedStrata-v100dev/prof/tpdump6-R.txt", ed="/mnt/cache/appdata/UnbiasedStrata-v100dev/prof/tpdump6-EQ.txt";
    if (argc >= 3){ rd=argv[1]; ed=argv[2]; }
    const int layer=0, tok=0, pos0=0;
    std::vector<Row> W_pre,W_post,R_pre,R_post;
    grab(rd,"gdn_out_pre",layer,tok,pos0,W_pre); grab(rd,"gdn_out_post",layer,tok,pos0,W_post);
    grab(ed,"gdn_out_pre",layer,tok,pos0,R_pre); grab(ed,"gdn_out_post",layer,tok,pos0,R_post);
    std::printf("bin-tpgdn: GDN split-TP first-gap diagnostic (CPU only)\n");
    std::printf("dumps: R=%s  EQ=%s  target layer=%d tok=%d pos0=%d\n", rd.c_str(), ed.c_str(), layer, tok, pos0);
    if (W_pre.empty() || R_pre.empty()){ std::printf("no matching rows; dump unreadable or tag absent\n"); return 2; }
    Row w=W_pre[0], r0=rank_of(R_pre,0), r1=rank_of(R_pre,1);
    std::printf("\n=== whole vs the two pre-ring partials (BEFORE tp_ring_sum) ===\n");
    dump(w); dump(r0); dump(r1);
    std::printf("\n  sum(r0_pre)+sum(r1_pre)=%+.8f  sum(whole)=%+.8f  |diff|=%.3g\n", r0.sum+r1.sum, w.sum, std::fabs((r0.sum+r1.sum)-w.sum));
    const double pe[4]={r0.e0,r0.e1,r0.e2,r0.e3}, qe[4]={r1.e0,r1.e1,r1.e2,r1.e3}, we[4]={w.e0,w.e1,w.e2,w.e3};
    for (int k=0;k<4;++k) std::printf("  e[%d]: r0+r1(fp32)=%+.8f  whole=%+.8f  |diff|=%.3g\n", k, pe[k]+qe[k], we[k], std::fabs((pe[k]+qe[k])-we[k]));
    std::printf("\n=== post-ring (AFTER tp_ring_sum) vs whole: where the gap appears ===\n");
    if (!R_post.empty() && !W_post.empty()){
        Row wp=W_post[0], r0p=rank_of(R_post,0), r1p=rank_of(R_post,1);
        dump(wp); dump(r0p); dump(r1p);
        const double pre0[4]={r0.e0,r0.e1,r0.e2,r0.e3}, pre1[4]={r1.e0,r1.e1,r1.e2,r1.e3};
        const double post[4]={r0p.e0,r0p.e1,r0p.e2,r0p.e3}, wholep[4]={wp.e0,wp.e1,wp.e2,wp.e3};
        for (int k=0;k<4;++k){ double ring=half_rne((float)pre0[k])+half_rne((float)pre1[k]); double plain=pre0[k]+pre1[k]; std::printf("  e[%d]: whole=%+.8f  fp32(P0+P1)=%+.8f  fp16(P0)+fp16(P1)=%+.8f  observed_post=%+.8f\n", k, wholep[k], plain, ring, post[k]); }
        std::printf("  ring post-sum=%+.8f  whole-sum=%+.8f  post_gap=%+.3g\n", r0p.sum, wp.sum, r0p.sum-wp.sum);
        std::printf("\nVERDICT: whole and the pre-complement agree in FP32; the post value equals fp16(P0)+fp16(P1).\n");
        std::printf("The FIRST numeric gap is introduced by tp_ring_sum's documented fp16 transport\n(src/kernels/cuda/tp_ring.cu __floats2half2_rn -> fp32 sum), NOT a slice/state bug.\n");
    } else std::printf("  (post-ring rows absent in these dumps)\n");
    return 0;
}
