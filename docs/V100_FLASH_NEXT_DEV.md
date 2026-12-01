# Qwen3.8-Flash-Next IQ3_XXS — Dual V100 (`qwen3.8-flash-next-strata-dev`)

Validated profile for **2× Tesla V100-PCIE-16GB (`sm_70`, PCIe Gen3, both on NUMA node 1)** + **2× Intel Xeon E5-2697 v4 @ 2.30 GHz (18C/36T each)** + **128 GiB RAM**.

## Key Engine Optimizations Included in This Branch

- **Hyper-connections (sFNX Q8S)**: `STRATA_HC_Q8=1`, `STRATA_HC_SFNX=1`, `STRATA_HC_SPLIT_DROP=1`, `STRATA_HC_SFNX_QFUSE=1` (incl. `T=5` `il`), `STRATA_HC_SFNX_GRID0=80`, `STRATA_HC_SFNX_SPLIT1=1`, `STRATA_HC_SFNX_GRID1=80`, `STRATA_HC_SFNX_U4=1` (128-bit `uint4` Q8S down loads + 2× fewer FMAs/scales).
- **MTP drafter**: `STRATA_MTP_HC_Q8=1`, `STRATA_MTP_FUSE_TAIL=1`, `STRATA_MTP_LAZY_CHAIN=1`, `--spec 4 --spec-min-p 0.78 --mtp-window 4096`.
- **On-device planning & pipeline launch**: `STRATA_GPU_PLAN=1`, `STRATA_PLAN_FIRST=1`, `STRATA_PL_FAST_LAUNCH=1`, `STRATA_FUSE_WAIT=2`, `STRATA_SKIP_PCIE_GRAPH=1`, `--pipeline-windows 2`.
- **NUMA parallel CPU split for expert misses**: `STRATA_CPU_SPLIT=1`, `STRATA_CPU_SPLIT_PAR=1`, `STRATA_CPU_NUMA_LOCALIZE=1`, `STRATA_CPU_IQ_ALL_EXACT1=1` (bit-exact AVX2 single-token IQ gate/up), `STRATA_CPU_DOWN_AVX2=2` (bit-exact AVX2 bit-plane `Q2_0` down on 30/48 layers + `IQ4_NL` `nt=1`), `--pcie-frac 0`, `--pool-workers 16`.
- **SM70 decode kernels**: `STRATA_SM70_TABLE=1`, `STRATA_EXPDEC=1`, `STRATA_EXPDEC_DOWN=1`, `STRATA_EXPDEC_DR=2`, `STRATA_EXP_LANES=1`, `STRATA_EXP_IQ2XS_FUSE=1`, `STRATA_EXP_GUM=1` (`DotGM` + zero-carry `nib_sign_pos4`), `STRATA_EXP_DOWN_GUM=1` (`DotDownGM` for `IQ4_NL`/`Q2_0` + `IQ2_S` `DotGM`), `STRATA_EXP_DOWN_FUSE=1` (fused `down` weighted `atomicAdd` into `hit_acc_` + 1-warp/CTA miss-only `combine`, drops 48 `copy_miss` launches and ~25 MB/win HBM2 traffic), `STRATA_MMVF_WIDE=1`, `STRATA_MMVF_WIDE_T1=1`, `STRATA_SH_OPT=1` (−144 launches/win), `STRATA_GPU_ROUTER_FUSE=1`, `STRATA_DOORBELL_FENCE2=0`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_B6_HEAD10=1`, `STRATA_B6_IQ4W3=1`, `STRATA_QIL=1`, `STRATA_IL_U1=1`, `STRATA_IL_T5=1`, `STRATA_IL_P21C=1`, `STRATA_MOE_FUSE=1`, `STRATA_GDN_SPLIT=1`, `STRATA_TOPK_SPLIT=1`, `STRATA_TOPK_SPLIT2=1` (bit-exact 11+11+10 zero-memset split top-k with 22-bit fast path), `STRATA_KV_COPY_OPT=1` (flattened parallel PCIe KV copy wave), `STRATA_SELECT_SIMT=1`, `STRATA_QSA_ROWS=0`, `STRATA_SCORES_HALVE=1`, `STRATA_SIDE_MIXER=2`.
- **PLE & host optimizations**: `--ple-io ram`, `STRATA_PLE_PRESTAGE=1` (zero-`madvise` on `mlock`ed PLE + `L00` `wait_flag_ge_or`), `STRATA_CKPT_POOL=1`, `STRATA_CKPT_THREADS=1`, `STRATA_KV_PREFETCH=1`, `STRATA_HANDOFF_PIPE=4`.
- **Diagnostics**: fixed `STRATA_MTP_TOP2=1` bonus-token rank counter on pipeline rollbacks (`generate.cpp`, `mtp.cpp`).

## Runtime Environment Variables (`qwen3.8-flash-next-strata-dev`)

```bash
STRATA_CPU_SPLIT=1
STRATA_CPU_SPLIT_PAR=1
STRATA_CPU_NUMA_LOCALIZE=1
STRATA_SM70_TABLE=1
STRATA_KV_PREFETCH=1
STRATA_SPLIT_MTP_BATCH=1
STRATA_PREFILL_CPU_SHARE=auto
STRATA_EXPDEC=1
STRATA_EXPDEC_DOWN=1
STRATA_EXPDEC_DR=2
STRATA_ROUTE_TAIL_SKIP=0
STRATA_DEQUANT_WIDE=1
STRATA_GDN_SPLIT=1
STRATA_ROUTER_FUSE=1
STRATA_HANDOFF_PIPE=4
STRATA_GR_DOWN_TG=1
STRATA_ATTN_DAILY=1
STRATA_QIL=1
STRATA_B6_MMVQ_ROWS=1
STRATA_SIDE_MIXER=2
STRATA_QSA_ROWS=0
STRATA_SCORES_HALVE=1
STRATA_SELECT_SIMT=1
STRATA_TOPK_SPLIT=1
STRATA_EXP_LANES=1
STRATA_B6_HEAD10=1
STRATA_B6_IQ4W3=1
STRATA_HC_Q8=1
STRATA_HC_SFNX=1
STRATA_HC_SPLIT_DROP=1
STRATA_HC_SFNX_GRID0=80
STRATA_HC_SFNX_QFUSE=1
STRATA_MOE_FUSE=1
STRATA_CKPT_POOL=1
STRATA_CKPT_THREADS=1
STRATA_MTP_HC_Q8=1
STRATA_MTP_FUSE_TAIL=1
STRATA_FUSE_WAIT=2
STRATA_SKIP_PCIE_GRAPH=1
STRATA_PLAN_FIRST=1
STRATA_GPU_PLAN=1
STRATA_PL_FAST_LAUNCH=1
STRATA_SHARED_FUSE_N1=1
STRATA_MTP_LAZY_CHAIN=1
STRATA_HC_SFNX_SPLIT1=1
STRATA_HC_SFNX_GRID1=80
STRATA_MMVF_WIDE=1
STRATA_GPU_ROUTER_FUSE=1
STRATA_DOORBELL_FENCE2=0
STRATA_PLE_PRESTAGE=1
STRATA_EXP_IQ2XS_FUSE=1
STRATA_EXP_GUM=1
STRATA_IL_U1=1
STRATA_IL_T5=1
STRATA_CPU_IQ_ALL_EXACT1=1
STRATA_EXP_DOWN_GUM=1
STRATA_MMVF_WIDE_T1=1
STRATA_SH_OPT=1
STRATA_IL_P21C=1
STRATA_TOPK_SPLIT2=1
STRATA_KV_COPY_OPT=1
STRATA_EXP_DOWN_FUSE=1
STRATA_HC_SFNX_U4=1
STRATA_CPU_DOWN_AVX2=2
```

## Engine Flags

```text
--pack /data/packs/iq3_xxs
--expert-cache auto --prefill auto
--spec 4 --spec-min-p 0.78 --mtp /data/mtp/rt --mtp-window 4096 --mtp-hnorm stream
--max-context 262144 --kv int8 --kv-resident 32768 --ple-io ram
--aux-cpus auto --host-core last --layer-split 25 --trim-stage-weights --pcie-frac 0
--gpu 2,3 --vram-reserve-mib 384 --vram-reserve-later-mib 368
--prompt-cache 64 --prompt-cache-every 1024
--conversation-cache-mib 20480 --conversation-cache-slots 30
--conversation-cache-min-tokens 8192 --conversation-cache-park-gain 16384
--pipeline-windows 2 --prefill-pipe 1 --pool-workers 16 --vision
```

## Measured Baseline (2× V100 16GB, IQ3_XXS)

- Decode 2K: **~159–169 tok/s** (mean 161.7 tok/s vs 157.8 tok/s, **+2.5%**; peaks up to 197 tok/s; **13.87 ms/win** vs 14.21 ms, 0 overlap; `fresh 17.56 ms` vs `17.96 ms`, 0 overlap)
- Decode 85K: **~132–135 tok/s** (mean 133.9 tok/s vs 129.3 tok/s, **+3.6%**; peaks up to 150 tok/s; `norm 14.54 ms` vs `14.69 ms`, `fresh 17.67 ms` vs `17.92 ms`, 0 overlap)
- Global window latency (3 alternating pairs, 2K + 85K): **14.17 ms/win** vs **14.44 ms/win** (**−0.28 ms/win**, 0 overlap); acceptance-normalized **14.25 ms/win** vs **14.50 ms/win** (**−0.25 ms/win**, 0 overlap); `fresh 17.62 ms` vs `17.94 ms` (**−0.32 ms**, 0 overlap); global **146.3 tok/s** vs **142.2 tok/s** (**+2.9%**)
- Quality: **58/58** (`arith 40/40`, `qcm 12/12`, `needle74k 6/6`), `cuda_err=0`
