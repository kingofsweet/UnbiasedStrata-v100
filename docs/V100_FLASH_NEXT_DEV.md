# Qwen3.8-Flash-Next IQ3_XXS — Dual V100 (`qwen3.8-flash-next-strata-dev`)

Validated profile for **2× Tesla V100-PCIE-16GB (`sm_70`, PCIe Gen3, both on NUMA node 1)** + **2× Intel Xeon E5-2697 v4 @ 2.30 GHz (18C/36T each)** + **128 GiB RAM**.

## Key Engine Optimizations Included in This Branch

- **Hyper-connections (sFNX Q8S)**: `STRATA_HC_Q8=1`, `STRATA_HC_SFNX=1`, `STRATA_HC_SPLIT_DROP=1`, `STRATA_HC_SFNX_QFUSE=1`, `STRATA_HC_SFNX_GRID0=80`, `STRATA_HC_SFNX_SPLIT1=1`, `STRATA_HC_SFNX_GRID1=80` (barrier-free split on GPU 1 alongside MTP).
- **MTP drafter**: `STRATA_MTP_HC_Q8=1`, `STRATA_MTP_FUSE_TAIL=1`, `STRATA_MTP_LAZY_CHAIN=1`, `--spec 4 --spec-min-p 0.78 --mtp-window 4096`.
- **On-device planning & pipeline launch**: `STRATA_GPU_PLAN=1`, `STRATA_PLAN_FIRST=1`, `STRATA_PL_FAST_LAUNCH=1`, `STRATA_FUSE_WAIT=2`, `STRATA_SKIP_PCIE_GRAPH=1`, `--pipeline-windows 2`.
- **NUMA parallel CPU split for expert misses**: `STRATA_CPU_SPLIT=1`, `STRATA_CPU_SPLIT_PAR=1`, `STRATA_CPU_NUMA_LOCALIZE=1`, `STRATA_CPU_IQ_ALL_EXACT1=1` (bit-exact AVX2 single-token IQ gate/up), `--pcie-frac 0`, `--pool-workers 16`.
- **SM70 decode kernels**: `STRATA_SM70_TABLE=1`, `STRATA_EXPDEC=1`, `STRATA_EXPDEC_DOWN=1`, `STRATA_EXPDEC_DR=2`, `STRATA_EXP_LANES=1`, `STRATA_EXP_IQ2XS_FUSE=1`, `STRATA_EXP_GUM=1` (`DotGM` + zero-carry `nib_sign_pos4`), `STRATA_MMVF_WIDE=1`, `STRATA_GPU_ROUTER_FUSE=1`, `STRATA_DOORBELL_FENCE2=0`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_B6_HEAD10=1`, `STRATA_B6_IQ4W3=1`, `STRATA_QIL=1`, `STRATA_IL_U1=1` (`U=1` sequential FP32 acc + Volta `T=1..5` tables + `IlQ6K`/`IlQ4K` `apply_rows` + `B6X<Q6K>` + MTP `T=1` IL head), `STRATA_IL_T5=1`, `STRATA_MOE_FUSE=1`, `STRATA_GDN_SPLIT=1`, `STRATA_TOPK_SPLIT=1`, `STRATA_SELECT_SIMT=1`, `STRATA_QSA_ROWS=1`, `STRATA_SIDE_MIXER=2`.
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
STRATA_QSA_ROWS=1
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

- Decode 2K: **~155–158 tok/s** (mean 156.4 tok/s vs 148.4 tok/s, 0 overlap; peaks up to 182 tok/s)
- Decode 85K: **~126–130 tok/s** (mean 128.3 tok/s; peaks up to 149 tok/s)
- Window latency (3 alternating pairs, 6,675 windows): **14.85 ms/win** neut (0 overlap vs 15.62 ms, −4.97%); **14.78 ms/win @ 85K** (0 overlap vs 15.40 ms, −3.99%); `spec 10.71 ms` vs `11.36 ms` (−5.65%, 0 overlap); `fresh 18.37 ms` vs `19.26 ms` (−4.63%, 0 overlap)
- Quality: **58/58** (`arith 40/40`, `qcm 12/12`, `needle74k 6/6`), `cuda_err=0`
