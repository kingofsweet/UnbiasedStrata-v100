# EXPERIMENTAL FORK — UnbiasedStrata Dual-V100 (`sm_70`)

> [!WARNING]
> **EXPERIMENTAL WORK IN PROGRESS — USE AT YOUR OWN RISK.**
>
> This repository is an **experimental fork** of [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata)
> heavily tuned for **Qwen3.8-Flash-Next (IQ3_XXS)** on a specific homelab setup:
> - **GPUs**: **2× Tesla V100-PCIE-16GB (`sm_70`, PCIe Gen3)** — **both attached to NUMA node 1**
> - **CPUs**: **2× Intel Xeon E5-2697 v4 @ 2.30 GHz** (18 cores / 36 threads each)
> - **RAM**: **128 GiB**
>
> - Many optimizations are opt-in via `STRATA_*` environment variables and tailored to `sm_70` / 2×16 GiB VRAM / PCIe Gen3 / dual-socket NUMA CPU-split.
> - See **[docs/V100_FLASH_NEXT_DEV.md](docs/V100_FLASH_NEXT_DEV.md)** for the full `qwen3.8-flash-next-strata-dev` configuration, active flags, and baseline measurements (~159–169 tok/s @ 2K, ~132–135 tok/s @ 85K, 14.17 ms/win, `fresh 17.62 ms`, `spec 10.14 ms`, 58/58 quality).
> - Branches and commits may change rapidly as experiments progress.

### Active `qwen3.8-flash-next-strata-dev` Flags & Optimizations

Baseline on **2× V100-PCIE-16GB (`sm_70`, both on NUMA node 1) + 2× Intel Xeon E5-2697 v4 (18C/36T each) + 128 GiB RAM**, Qwen3.8-Flash-Next `IQ3_XXS`: **~159–169 tok/s @ 2K** (mean 161.7 tok/s, peaks 197 tok/s, **13.87 ms/win**), **~132–135 tok/s @ 85K** (mean 133.9 tok/s, peaks 150 tok/s) (**14.17 ms/win** global, `fresh 17.62 ms`, `spec 10.14 ms`, **58/58 quality gate**, 0 overlap across 3 alternating pairs).

| Flag / Option | Role | Bit-exact? | Impact / Notes | Scope |
|---|---|---:|---|---|
| **Hyper-connections (sFNX Q8S)** | | | | |
| `STRATA_HC_Q8=1` `STRATA_HC_SFNX=1` `STRATA_HC_SPLIT_DROP=1` | Quantizes HC projections to Q8S (drops BF16 copy) and fuses HC read into `k_hc` | No (Q8S, 58/58 pass) | Large decode win + frees VRAM for expert cache | SM70 / CUDA |
| `STRATA_HC_SFNX_QFUSE=1` | Writes `q8_1` + interleaved activation image directly inside `k_hc` | Exact vs `k_hc` + quant | Drops 48 quantize launches/window | CUDA |
| `STRATA_HC_SFNX_GRID0=80` `STRATA_HC_SFNX_GRID1=80` `STRATA_HC_SFNX_SPLIT1=1` `STRATA_HC_SFNX_U4=1` | Full 80-SM grid on both V100s; barrier-free split on GPU 1 + 128-bit `uint4` Q8S down loads (2× fewer loads/scales/FMAs) + `T=5` `il` qfuse | Coherent (~1 ULP vs `uint2`) | `U4`: −0.13 ms/win (−0.19 ms @ 2K, `spec 10.24 ms`) | 80-SM V100 + pipe |
| `STRATA_MTP_HC_Q8=1` `STRATA_MTP_FUSE_TAIL=1` | Q8S split `k_hc` + fused tail inside MTP drafter layer | No (Q8S draft only; target verify exact) | Faster draft chain on GPU 1 | CUDA |
| **Pipeline & Speculative Decoding** | | | | |
| `--pipeline-windows 2` `--layer-split 25` | Overlaps Stage 0 (L0–24, GPU 0) and Stage 1 (L25–47 + MTP, GPU 1); balances larger upper-layer IQ3_XXS experts across GPUs | Exact (greedy) | −0.17 ms/win vs split 24 (`spec 11.11 ms`, `fresh 19.12 ms`) | Dual GPU |
| `--spec 4 --spec-min-p 0.78 --mtp-window 4096` | Cuts low-confidence drafts early to reduce costly pipeline rollbacks | Exact (speculative) | Tuned for dual-V100 fresh/spec cost ratio | System-specific |
| `STRATA_MTP_LAZY_CHAIN=1` | Launches MTP chain steps lazily and seals as soon as `p_on < theta` or cutoff hits | Bit-exact | Cuts wasted draft work on GPU 1 | Universal |
| `STRATA_GPU_PLAN=1` `STRATA_PLAN_FIRST=1` `STRATA_FUSE_WAIT=2` `STRATA_SKIP_PCIE_GRAPH=1` | On-device VRAM hit plan + early host doorbell + fused wait flag | Bit-exact | Cuts per-layer host/GPU sync overhead | Universal / Hybrid |
| `STRATA_PL_FAST_LAUNCH=1` | Launches critical-path Stage 1 (`L1`) before speculative `L0(B)` / next MTP chain | Bit-exact | ~−0.19 ms on fresh windows | Multi-GPU pipe |
| **CPU Expert Split (NUMA) & Memory** | | | | |
| `STRATA_CPU_SPLIT=1` `STRATA_CPU_SPLIT_PAR=1` `STRATA_CPU_NUMA_LOCALIZE=1` `STRATA_CPU_IQ_ALL_EXACT1=1` `STRATA_CPU_DOWN_AVX2=2` `--pool-workers 16` | Splits expert misses across dual-socket NUMA pools + bit-exact AVX2 single-token IQ gate/up + AVX2 bit-plane `Q2_0` down (30/48 layers) & `IQ4_NL` `nt=1` | Bit-exact (`Q2_0`) | `EXACT1`: −11% CPU gate/up; `DOWN_AVX2=2`: −10% CPU down, −0.09 ms/win | NUMA / AVX2 |
| `--pcie-frac 0` `--vram-reserve-mib 384` `--vram-reserve-later-mib 368` `--kv-resident 32768` | Keeps all misses on CPU (faster than PCIe Gen3 H2D) and maximizes VRAM expert slots (+40 slots on GPU 1, 176 MiB free post-capture) | Exact | Tightly tuned for 2×16 GiB VRAM + PCIe Gen3 | System-specific |
| `STRATA_KV_PREFETCH=1` `STRATA_HANDOFF_PIPE=4` `STRATA_CKPT_POOL=1` `STRATA_CKPT_THREADS=1` | Async KV prefetch, pipelined handoff, parallel checkpointing | Bit-exact | Cuts long-context stalls and checkpoint pauses | Universal |
| `--ple-io ram` `STRATA_PLE_PRESTAGE=1` `--conversation-cache-mib 20480` | Locks 27 GiB PLE table in RAM (skips 64 `madvise` syscalls/window), pre-gathers PLE before graph launch so `L00` uses `wait_flag_ge_or` (skip on 0-miss); 20 GiB conv cache (~660K tokens) | Bit-exact | −0.28 ms (`ram`) + −0.30 ms (`PRESTAGE` + zero-`madvise`) | RAM / SSD |
| **Router Chain & SM70 Decode Kernels** | | | | |
| `STRATA_GPU_ROUTER_FUSE=1` `STRATA_DOORBELL_FENCE2=0` *(+ `route_multi` `STACK:0`)* | Eliminates 64 B local-memory spill in router top-10, fuses top-10 + hybrid plan + early doorbell, drops redundant post-doorbell PCIe fence | Bit-exact | −0.35 to −0.40 ms/win (~−0.58 ms fresh with `WIDE=1`) | Universal / CUDA |
| `STRATA_MMVF_WIDE=1` `STRATA_MMVF_WIDE_T1=1` | 64-thread 128-bit (`uint4`/`float4`) single-wave BF16 GEMV for router/wide matrices (`n_out >= 256, T >= 1`) + fused `w_sgi` aux output (`AUX=true`) | FP32 ~1e-6 vs FP64 | −1.7 to −3.0 µs/layer on 2560×512 router + folds shared scalar gate into router launch | SM70 V100 |
| `STRATA_SH_OPT=1` | Reuses `hc_sfnx_qfuse` `nat_xq_` inside `shared_expert_multi` (race-free with `sh_fork`), reads router aux scalar gate, applies `sigmoid(g) * shared` inside `combine_hits_select` | Coherent (~1 ULP vs 8-warp `w_sgi`) | −144 launches/window; −0.33 to −0.36 ms/win (−0.66 ms @ 85K combined with `DOWN_GUM` + `WIDE_T1`) | SM70 / CUDA |
| `STRATA_EXP_IQ2XS_FUSE=1` `STRATA_EXP_GUM=1` `STRATA_EXP_DOWN_GUM=1` `STRATA_EXP_DOWN_FUSE=1` | Fused `IQ2_XS`, `DotGM`/`DotDownGM` multi-token decode + fused `down` weighted `atomicAdd` into `hit_acc_` with 1-warp/CTA miss-only `combine` (`STRATA_COMBINE_DIRECT=1` for bit-exact fallback) | Coherent (`atomicAdd` ~1 ULP; 58/58 pass) | `DOWN_FUSE`: drops 48 `copy_miss` launches & ~25 MB/win HBM2 traffic, −0.29 ms/win | SM70 V100 |
| `STRATA_SM70_TABLE=1` `STRATA_EXPDEC=1` `STRATA_EXPDEC_DOWN=1` `STRATA_EXPDEC_DR=2` `STRATA_EXP_LANES=1` `STRATA_MOE_FUSE=1` | SM70 tuned grouped MoE gate/up/down kernels and fused SwiGLU/quant | Bit-exact (vs SM70 ref) | Higher HBM2 utilization on Volta | SM70 V100 |
| `STRATA_B6_MMVQ_ROWS=1` `STRATA_B6_HEAD10=1` `STRATA_B6_IQ4W3=1` `STRATA_QIL=1` `STRATA_IL_U1=1` `STRATA_IL_T5=1` `STRATA_IL_P21C=1` | Interleaved `q8_1` MMVQ (`IlQ6K`/`IlQ4K`/`IlQ5K`/`IlIQ4XS` `apply_rows` row-sharing, new `IlIQ3S`, Volta `U=1` + `T=1..5` tables incl. `Q5_K` head `T=2/3/4/5`) | FP32 reassoc (~1 ULP; `U1=0` 585/585 0-bit exact) | `IlIQ3S` −45..49%; Q5_K head `T=3` 761→697 µs, `T=5` 1221→885 µs | SM70 V100 |
| `STRATA_GDN_SPLIT=1` `STRATA_SIDE_MIXER=2` `STRATA_QSA_ROWS=0` `STRATA_SCORES_HALVE=1` `STRATA_SELECT_SIMT=1` `STRATA_TOPK_SPLIT=1` `STRATA_TOPK_SPLIT2=1` `STRATA_KV_COPY_OPT=1` `STRATA_ATTN_DAILY=1` `STRATA_GR_DOWN_TG=1` `STRATA_DEQUANT_WIDE=1` | Split GDN, side-stream overlap, warp-halving QSA scorer (`SCORES_HALVE=1`), 11+11+10 zero-memset split top-k (`TOPK_SPLIT2=1`), flattened parallel PCIe KV copy (`KV_COPY_OPT=1`) | Bit-exact | `SCORES_HALVE`: −0.10 ms; `TOPK_SPLIT2`: −0.09 ms; `KV_COPY_OPT`: −0.14 ms (−0.19 ms @ 85K) | SM70 / CUDA |
| `STRATA_ROUTE_TAIL_SKIP=0` `STRATA_SPLIT_MTP_BATCH=1` `STRATA_PREFILL_CPU_SHARE=auto` | Exact routing (no tail skip), split MTP batch, auto CPU share on prefill | Exact | Preserves full quality + faster prefill | Universal |

> *Note: `STRATA_ROUTER_FUSE=1` and `STRATA_SHARED_FUSE_N1=1` are kept in the env block for compatibility but are currently superseded when `STRATA_GPU_PLAN=1` is active (and `STRATA_MMVF_ROWS` is off on V100).*

#### Current `qwen3.8-flash-next-strata-dev` Config (Docker / llama-swap)

```yaml
qwen3.8-flash-next-strata-dev:
  name: "Qwen3.8 Flash Next IQ3_XXS (dev)"
  checkEndpoint: /health
  useModelName: "qwen3.8-flash-next-iq3_xxs-dev"
  unloadTimeout: 600
  cmd: >-
    docker run --init --rm --name zz-flash-dev
    --gpus all
    --cpuset-cpus=0-71
    --cap-add=SYS_NICE
    --network host
    --ulimit memlock=-1
    -v /path/to/data:/data
    -v /path/to/bin:/b:ro
    -e LD_LIBRARY_PATH=/b
    -e STRATA_CPU_SPLIT=1
    -e STRATA_CPU_SPLIT_PAR=1
    -e STRATA_CPU_NUMA_LOCALIZE=1
    -e STRATA_SM70_TABLE=1
    -e STRATA_KV_PREFETCH=1
    -e STRATA_SPLIT_MTP_BATCH=1
    -e STRATA_PREFILL_CPU_SHARE=auto
    -e STRATA_EXPDEC=1
    -e STRATA_EXPDEC_DOWN=1
    -e STRATA_EXPDEC_DR=2
    -e STRATA_ROUTE_TAIL_SKIP=0
    -e STRATA_DEQUANT_WIDE=1
    -e STRATA_GDN_SPLIT=1
    -e STRATA_ROUTER_FUSE=1
    -e STRATA_HANDOFF_PIPE=4
    -e STRATA_GR_DOWN_TG=1
    -e STRATA_ATTN_DAILY=1
    -e STRATA_QIL=1
    -e STRATA_B6_MMVQ_ROWS=1
    -e STRATA_SIDE_MIXER=2
    -e STRATA_QSA_ROWS=0
    -e STRATA_SCORES_HALVE=1
    -e STRATA_SELECT_SIMT=1
    -e STRATA_TOPK_SPLIT=1
    -e STRATA_EXP_LANES=1
    -e STRATA_B6_HEAD10=1
    -e STRATA_B6_IQ4W3=1
    -e STRATA_HC_Q8=1
    -e STRATA_HC_SFNX=1
    -e STRATA_HC_SPLIT_DROP=1
    -e STRATA_HC_SFNX_GRID0=80
    -e STRATA_HC_SFNX_QFUSE=1
    -e STRATA_MOE_FUSE=1
    -e STRATA_CKPT_POOL=1
    -e STRATA_CKPT_THREADS=1
    -e STRATA_MTP_HC_Q8=1
    -e STRATA_MTP_FUSE_TAIL=1
    -e STRATA_FUSE_WAIT=2
    -e STRATA_SKIP_PCIE_GRAPH=1
    -e STRATA_PLAN_FIRST=1
    -e STRATA_GPU_PLAN=1
    -e STRATA_PL_FAST_LAUNCH=1
    -e STRATA_SHARED_FUSE_N1=1
    -e STRATA_MTP_LAZY_CHAIN=1
    -e STRATA_HC_SFNX_SPLIT1=1
    -e STRATA_HC_SFNX_GRID1=80
    -e STRATA_MMVF_WIDE=1
    -e STRATA_GPU_ROUTER_FUSE=1
    -e STRATA_DOORBELL_FENCE2=0
    -e STRATA_PLE_PRESTAGE=1
    -e STRATA_EXP_IQ2XS_FUSE=1
    -e STRATA_EXP_GUM=1
    -e STRATA_IL_U1=1
    -e STRATA_IL_T5=1
    -e STRATA_CPU_IQ_ALL_EXACT1=1
    -e STRATA_EXP_DOWN_GUM=1
    -e STRATA_MMVF_WIDE_T1=1
    -e STRATA_SH_OPT=1
    -e STRATA_IL_P21C=1
    -e STRATA_TOPK_SPLIT2=1
    -e STRATA_KV_COPY_OPT=1
    -e STRATA_EXP_DOWN_FUSE=1
    -e STRATA_HC_SFNX_U4=1
    -e STRATA_CPU_DOWN_AVX2=2
    --entrypoint sh
    unbiased-strata:latest
    -c "exec /b/unbiased-strata --engine /b/strata
        -m /data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
        --port <PORT> --alias qwen3.8-flash-next-iq3_xxs-dev
        --reasoning on --reasoning-format deepseek --reasoning-effort medium
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --sse-ping-interval 10
        --mmproj /data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf --threads 8 --
        --pack /data/packs/iq3_xxs
        --native /data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
        --ple-gguf /data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
        --expert-profile /data/packs/iq3_xxs/expert-profile.bin
        --expert-cache auto --prefill auto
        --spec 4 --spec-min-p 0.78
        --mtp /data/mtp/rt --mtp-window 4096 --mtp-hnorm stream
        --mtp-draft-vocab /data/draft_vocab_fr.bin
        --max-context 262144 --kv int8 --kv-resident 32768
        --ple-io ram --aux-cpus auto --host-core last
        --layer-split 25 --trim-stage-weights --pcie-frac 0
        --gpu 2,3 --vram-reserve-mib 384 --vram-reserve-later-mib 368
        --prompt-cache 64 --prompt-cache-every 1024
        --conversation-cache-mib 20480 --conversation-cache-slots 30
        --conversation-cache-min-tokens 8192 --conversation-cache-park-gain 16384
        --pipeline-windows 2 --prefill-pipe 1 --pool-workers 16 --vision"
  cmdStop: docker stop zz-flash-dev
```

---

## Credits and license

The engines are PolyStrata's, by VecSzn and contributors, built on [Strata](https://github.com/Niko1221/Strata) by
Niko1221. The front end is built from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)'s server, common and
mtmd code. Qwen3.8-Flash-Next and Qwen3.6-35B-A3B are by the Qwen team; the IQ3_XXS GSQ-RCO file is
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)'s, the Qwen3.6 files are
[Unsloth](https://huggingface.co/unsloth)'s. Upstream's full credits: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits).
MIT License ([LICENSE](LICENSE)); some parts and every model have their own licenses
([which ones](docs/HOW_IT_WORKS.md#license)).

# UnbiasedStrata 2 - note from a human.


Issues with Strata / PolyStrata:

* piping instructions from markdown into agent == bad idea
* replacing components at build-time or runtime isn't great
* desired: clone; submodule init; make; situation

UnbiasedStrata aims to be the suckless (dwm) variant of Strata.

It's been vetted in a few ways:
* agents went through and verified kernels to the difference between CPU/GPU within llama.cpp
* full a run of Qwen 3.8 Flash Next over Bob-bench wide test set with a high score.


This wouldn't exist without llama.cpp.

without Niko's Strata.

Without PolyStrata either.

Use at your own risk. Works on my machine.


# AI generate nonsense from here on out



A fork of [PolyStrata](https://github.com/VecSzn/PolyStrata) v0.1.45-poly.1 that keeps its two inference engines
unchanged and replaces everything around them: no installer, no downloads at build or start, no Python between a
request and a token. One `make build` on a Linux box with an NVIDIA card produces the engines and a C++ front end,
`unbiased-strata`, that serves an OpenAI-style chat API from llama.cpp's own server code. The target is one NVIDIA GPU,
Pascal or newer, CUDA 12.x, Linux x86-64, on a machine that may have no network at all. What was changed and why is in
[UPSTREAM.md](UPSTREAM.md); the plan this follows is [PLAN.md](PLAN.md).

```
git clone <this repo> && cd UnbiasedStrata
git submodule update --init          # shallow, third_party/llama.cpp @ robertkarl/llama.cpp UnbiasedStrata (a6de9af3)
make build                           # build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata}
make test                            # the front end against a fake engine; no GPU, no model
```

## Box setup — CliffsNotes

Guest, both cards:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends git cmake build-essential gcc-13 nvidia-cuda-toolkit linux-headers-amd64
python3 -m venv ~/venv-strata && ~/venv-strata/bin/pip install -r tools/requirements.txt   # offline pack tools only
nvcc --version | tail -1                                        # CUDA 12.4.131
g++-13 --version | head -1                                      # template default is 14.2; nvcc 12.4 accepts <= 13 (#1645)
cmake --version | head -1                                       # 3.31.6, needs >= 3.24
python3 --version; curl --version | head -1                     # make test needs both
nvidia-smi --query-gpu=driver_version --format=csv,noheader     # 550.163.01
ls /lib/modules/$(uname -r)/updates/dkms/ | head -1             # DKMS module must exist for the running kernel
sudo apt-get install -y --no-install-recommends linux-headers-amd64   # before the first reboot after an apt kernel upgrade
df -h /                                                         # toolkit costs ~8 GB
```

Pascal — GTX 1080 Ti, compute 6.1:

```bash
nvcc --list-gpu-arch | grep -q compute_61                       # CUDA 13 has no sm_61; stay on 12.4
nvidia-smi --query-gpu=driver_version --format=csv,noheader     # 550 is below CUDA 13's requirement (>= 580)
git clone https://github.com/robertkarl/UnbiasedStrata && cd UnbiasedStrata
JOBS=4 make test                                                # no GPU, no model
JOBS=4 make build CUDA_ARCHS=61                                 # -DSTRATA_EXPERIMENTAL_SM60=ON, -ccbin /usr/bin/g++-13; 15 min, 398 MB, 53 warnings
```

Ada — RTX 4090, compute 8.9:

```bash
git clone https://github.com/robertkarl/UnbiasedStrata && cd UnbiasedStrata
make test
make build CUDA_ARCHS=89                                        # 6m40 on 16 cores, 557 MB, 0 warnings
```

## Run

```
unbiased-strata --engine <strata|strata-poly|strata-dsv41|path> -m <model.gguf> [llama-server options] -- <engine options>
```

`-m` names the GGUF the vocabulary and chat template are read from; no tensors are loaded from it by the front end.
`--engine` takes a path, or a bare name looked up beside the program. Everything before `--` is a `llama-server`
option (`--host`, `--port`, `--api-key`, `--alias`, `--temp`, `--top-k`, `--top-p`, `--min-p`,
`--reasoning-format`, `--chat-template-kwargs`, `--sse-ping-interval`, ...); everything after `--` goes to the
engine, which is started as a child process with `--serve` added and spoken to over its line protocol
([docs/BACKENDS.md](docs/BACKENDS.md)). Where the model ends up (GPU cache, pinned RAM, SSD) and the three expert
modes: [docs/MEMORY_LAYOUT.md](docs/MEMORY_LAYOUT.md). The server answers `/v1/chat/completions` (streaming and not), `/v1/models`,
`/health`, `/props`, `/tokenize`, `/detokenize`, as llama.cpp's server does, one request at a time.

```
build/bin/unbiased-strata --engine build/bin/strata-poly \
  -m /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --host 127.0.0.1 --port 18091 --alias qwen3.6-35b-a3b-ud-q3_k_m \
  -- --model /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768 \
     --expert-profile /models/expert-profile-q3km.txt --tail-skip 6
```

With pictures, add `--mmproj /models/mmproj-F16.gguf` (the projector from the same `-MTP` repository) and
`--threads N` for the encoder before the `--`. The front end checks the projector's width against the model's at
start, encodes each picture with llama.cpp's mtmd and hands the rows to the engine over upstream's `GENI`
protocol. A picture is at most 300 rows by default (upstream's installer's CPU setting; `--image-max-tokens`
changes it), which read a 1920x1080 dashboard correctly in 15 s of encoding on a Ryzen 7 1700.
Flash-Next through `strata` takes the same `--mmproj` (its own BF16 projector) and also needs `--vision` after the
`--`, or the engine refuses the rows ("this engine was started without --vision"); checked on the 4090, 2026-10-20.

**Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS** (`strata`; the two GGUF shards, the pack directory made from shard 1, the MTP
draft directory). On the 24 GB card:

```
build/bin/unbiased-strata --engine build/bin/strata \
  -m /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 18090 --alias qwen3.8-flash-next-iq3_xxs --sse-ping-interval 10 \
  -- --pack /models/pack-iq3-xxs \
     --native /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
     --ple-gguf /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
     --expert-profile /models/pack-iq3-xxs/expert-profile.bin \
     --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp /models/mtp \
     --max-context 65536 --kv int8 --ple-io ram --pool-workers 15 --kv-resident 32768
```


**DeepSeek-V4.1-Flash-1017, ISTA-DASLab IQ2_XXS** (`strata-dsv41`, Strata v0.2.4's third engine; the four shards,
the shared Engram file, Unsloth's DSpark drafter and a pack directory made from them): [docs/DEEPSEEK41.md](docs/DEEPSEEK41.md).

```
build/bin/unbiased-strata --engine build/bin/strata-dsv41 \
  -m /models/dsv41/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf \
  --host 127.0.0.1 --port 11434 --alias deepseek-v4.1-flash-1017-ista-iq2_xxs --sse-ping-interval 10 \
  --chat-template-file data/dsv41/chat_template-ista-1017.jinja --temp 1.0 --top-p 1.0 --min-p 0.0 --top-k 64 \
  -- --pack /models/dsv41/IQ2_XXS/maya-ds4 --max-context 131072 --dspark auto --gpus 0
```

### Preparing a Flash-Next pack

`strata-poly` reads a GGUF as it is. `strata` needs a pack directory and an MTP draft directory made once, offline
except for the draft download, with upstream's tools (`tools/requirements.txt`: numpy, regex; `gguf-py` comes from the
submodule). This is what upstream's installer ran. Re-run in this fork on 2026-10-20 on three hosts; the MTP directory
came out byte-identical each time, so it is published, with the commands and hashes, at
https://huggingface.co/robertkarl/UnbiasedStrataPacks: copy it instead of fetching and quantizing.

```
python tools/iq_pack.py --gguf <shard1> --out <pack>             # --compat-bf16 for Unsloth files
STRATA_SOURCE=huggingface python tools/mtp_fetch.py fetch --out <mtp>
python tools/mtp_pack.py --src <mtp> --experts q2_0 --out <mtp>/mtp-q2_0.gguf
python tools/mtp_rt.py --gguf <mtp>/mtp-q2_0.gguf --out <mtp>/rt
cp data/draft_vocab.bin <mtp>/rt/draft_vocab.bin
```

Model files themselves are downloaded on a machine with network access and copied to the inference box; the fork does
not fetch them. The files that have been served, with sizes and SHA-256, are in
[docs/MODEL-FILES.md](docs/MODEL-FILES.md).

## Measured

Each number came from a run directory with the command, the raw client output, the server log and the model files'
checksums; the per-run records were removed from the tree on 2026-10-19 and are in git history at commit 7551f138 (`git checkout 7551f138 -- bench/unbiased bench/results`). What stays in `bench/` is
reusable tooling only: upstream's `bench_vs_llama.py` and its corpus, the kernel probes, and `bench/correctness/`, the
teacher-forced harness of the correctness checks. Tokens per second, median of 3 runs. Upstream is PolyStrata v0.1.45-poly.1 with its Python
server, on the same card, the same files, the same client, back to back.

**Upstream versus this fork, RTX 3090, 2026-10-18** (the step-9 record, in history at 7551f138; the client is
upstream's `tools/strata_bench.py --runs 3 --long` plus a three-document sustained supplement):

| Model | Workload | upstream | fork |
| --- | --- | --- | --- |
| Flash-Next IQ3_XXS, 64K ctx | chat decode | 87.1 | 103.1 |
| | sustained decode, 512 tokens | 105.1 | 119.1 |
| | prefill 4K / 16K / 32K | 1924 / 2342 / 2393 | 2065 / 2531 / 2616 |
| | agent turn decode | 110.6 | 116.8 |
| Qwen3.6 UD-Q3_K_M, 32K ctx | chat decode | 220.8 | 213.5 |
| | sustained decode, 512 tokens | 207.6 | 200.0 |
| | prefill 4K / 16K | 3652 / 3570 | 3822 / 3486 |
| | agent turn decode | 194.0 | 186.9 |

Flash-Next: the fork is ahead on every workload. Qwen3.6: decode is within the run-to-run range; 16K prefill is 2.3 %
slower with non-overlapping ranges and is recorded as an open finding. The two engines were built separately in the
two trees, so an engine-build difference is not excluded.

**pi on a fixed coding task** (pi 0.85.1, Flash-Next on the 3090, three runs a side, `…-step9/row3/`): every run
completed the task. Generated tokens per wall-clock second, the whole run: upstream 72.1, fork 76.6 (medians); the raw
wall times (36.3 vs 44.7 s) follow the length of each sampled trajectory.

**Short-prompt decode through the fork, first end-to-end runs** (`…-step6/`, 2026-10-17; ranges over the smoke
requests, not medians of a benchmark):

| Model | RTX 3090 | RTX A6000 |
| --- | --- | --- |
| Qwen3.6 UD-Q3_K_M | 211 to 227 | 214 to 235 |
| Qwen3.6 UD-IQ4_XS | 205 to 245 | 207 to 215 |

Greedy answers to the same prompt were identical on the two boxes and identical to upstream on the pod for both
Flash-Next and Qwen3.6 (text and token count). Against llama.cpp at the pinned commit (PLAN.md step 12,
harness `bench/correctness/`, record in history at 7551f138, 2026-10-18 on the A6000): teacher-forced on 16 sequences per model, both engines' per-step
distributions are as close to llama.cpp's GPU run as llama.cpp's own CPU run is (mean KL 0.6 to 1.2x that spread on every
set and arm), and the greedy token agrees at every position with a 0.5-nat margin except a handful of near ties per arm
(Qwen3.6: 4 of 2,700; Flash-Next: 0 to 4 of about 2,880 depending on the arm). The findings, each with a ticket, are in
that directory's README: upstream's own `poly_expert_parity` exceeds its bound on one expert; speculation is not bitwise
inert above 4-token windows (it passes the KL gate); `strata`'s bits depend on the free VRAM at start when not every
expert fits the card. Extended 2026-10-19 to DeepSeek V4 Flash UD-IQ2_XXS and GLM 5.3 Flash 3.0bit on a 2x RTX PRO 6000 pod (section 8 of that record): T2 holds on every set and arm, 0.69 to 1.13x llama.cpp's own CPU-vs-GPU spread; a handful of 0.5-nat-margin flips per model where both llama.cpp runs agree (USTRAT-10); on GLM the draft block's VRAM moves 52 experts to the CPU, so its answers are not bitwise the no-draft ones (USTRAT-9); and llama.cpp master's CPU run differs from the pinned commit's by as much as the engine does, so the DeepSeek numbers are against 3cf03257 specifically (USTRAT-11).

**Model acceptance (PLAN.md step 13, 2026-10-19).** A coding agent (pi 0.85.1, in a container with tools, sampled as
the model card asks) completed four work items through the fork's server with every served model: a Markdown
table-of-contents CLI with tests, an HTTP key-value store with persistence, three planted bugs, and a browser
Minesweeper that a headless browser can play; Minesweeper again at temperature 1.0. Flash-Next IQ3_XXS and Qwen3.6
UD-Q3_K_M on an RTX 3090 and Qwen3.6 UD-IQ4_XS on the A6000 pass as is (the IQ4_XS temperature-1.0 page threw a
`ReferenceError` of the agent's own making); DeepSeek V4 Flash UD-IQ2_XXS and GLM 5.3 Flash 3.0bit on a B200 pass
after the two fixes under "Known limits" (argument order; GLM's architecture name in the vocabulary load). The
API-only checks (`frontend/tests/acceptance-real-engine.sh`) hold decode and prompt reading within 15 % of step 9 on
the 3090 (Flash-Next with the installer's `--pool-workers 15`; 24 costs 14 %) and record the first B200 figures
(72 and 74 tok/s decode on one card). Record: the step-13 directory, in history at 7551f138. pi's compaction defaults (reserve 16K, keep the last 20K tokens) assume a window well above 64K: against a server at `--max-context 32768` a long pi session compacts to no effect and then sends `max_tokens: 1` ("Response was truncated before completion"); serve 128K or more to pi, or lower pi's `compaction` settings (USTRAT-8).


