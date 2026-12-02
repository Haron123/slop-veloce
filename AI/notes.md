# glm-veloce: notes

Reference for [README.md](../README.md): what the fork does, measured numbers, run options, where the code lives, how
to measure changes and what was learned about performance on gfx906.

glm-veloce is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), by way of
[castagna-veloce](https://github.com/benpeterson40/castagna-veloce), tuned to run one model as fast as possible on one
machine: **Qwen3.8 Flash-Next (IQ3_XXS) on two AMD Instinct MI50 32 GB cards (gfx906)**. It uses the normal llama.cpp
tools (`llama-server` with its OpenAI-compatible API, `llama-bench`, `llama-perplexity`); everything that
makes it faster happens inside the GPU backend, the scheduler and the speculative decoding loop.

## Benchmarks

Test machine: 2x MI50 32 GB (V420 VBIOS), Xeon E5-2680 v4, 30 GB RAM, SATA SSD. Single user.

**Tensor split (both GPUs work on every layer), 150 W cap, stock HBM clock (1000 MHz), 2026-12:**

| Test | Speed |
|---|---|
| Server with MTP (2 drafts), mixed suite: 12 Q&A prompts + 3000-token code answer + 16K-token code context, greedy | **113.5 t/s** average (69 % of drafts accepted) |
| `llama-bench` tg128, no speculative decoding | 81 t/s |
| Server, 12,151-token prompt | ~780 t/s prompt processing |
| `llama-bench` pp512 (new random text every run) | ~530 t/s (half of it is SSD reads of the PLE table, see below) |

**Layer split (stages alternate between the cards), HBM at 1180 MHz (an overclock no longer used), 2026-11:**

| Test | 120 W cap | 178 W cap |
|---|---|---|
| `llama-bench` tg128 | 75.3 t/s | 80.3 t/s |
| Server with MTP, "write an i2c master in vhdl", 3000 tokens, greedy | | 104.8 t/s |
| Server, 12,151-token prompt | 942 t/s | |
| `llama-bench` at 32K tokens of context | 64.6 t/s | |

How much MTP helps depends on how predictable the text is: code and math run fastest, short stories slowest.

**Compared with castagna-veloce** (commit `3483d46`), same model and machine, layer split, 120 W, greedy: 33.3 ->
71.4 t/s generation over 13 open prompts, graded tasks 54/54 on both, KL divergence vs castagna's prefill 0.0094 on both.
The outputs differ from the baseline only by floating point rounding (different summation order in fused kernels).

Tensor split generates faster; layer split prefills faster and draws less power per token.

## What this fork changes

- **Decode kernels written for gfx906**: hyper-connection (HC) projections, the MoE router with its top-10 selection,
  routed experts in this quantization's i-quant formats (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_xs, iq4_nl, q2_0),
  the shared expert, the gated delta net layers and the sparse attention (QSA).
- **Tensor split decode as one captured graph per GPU** with a GPU-to-GPU AllReduce kernel (P2P push, flag, bounded wait).
- **MTP verify path (3 tokens per step)**: dedicated 2..4-token kernels for every hot op, so a verify step costs about
  1.8x a single-token step instead of 3x.
- **Layer split with several stages per GPU** (`-ts 1,1,1,1,1,1`) and a clock keep-alive between tokens.
- **MTP drafting**: device top-k for the drafter, speculative sampling that keeps the target distribution exact,
  drafter attention window, KV-only prompt catch-up, pooled keys that survive rollbacks.
- **Prefill**: GEMM tiles for the expert and dense matrices in this quantization's formats.
- **Per-layer embedding (PLE) table**: the 27 GB table stays memory-mapped; rows are requested ahead of use.
- **Weight keeper** (`tools/mi50/keeper.sh`): a background process holds the weights in VRAM, so a restarted server or
  benchmark maps them in about a second instead of reading them from disk for two minutes.

All optimizations are on by default; most have an environment switch to turn them off for A/B comparisons
(`grep getenv ggml/src/ggml-cuda/*.cu`).

## Build

ROCm 7.2 and a compiler that still supports gfx906 (here TheRock core-10.1 at `/opt/rocm/core-10.1`):

```
cmake -S . -B build-sub -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++ -DGGML_SCHED_MAX_COPIES=8 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-sub -j$(nproc) --target llama-server llama-bench llama-perplexity
```

A clean build takes about four minutes on 28 threads. If the build runs out of memory, use fewer jobs (`-j12`). The
built-in Web UI needs `-DLLAMA_BUILD_UI=ON` (its prebuilt assets are pinned with `-DLLAMA_UI_VERSION_PIN=b11108`).

## Model files

| File | Size | Notes |
|---|---|---|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` + `-00002-of-00002.gguf` | 47 GB + 29 GB | the second part is the PLE table, which stays in system RAM |
| `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (optional, MTP drafter) | 2.8 GB | [download](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/38bb39ee97821de2c9009abb7e93950eec396e66/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) |
| `mmproj-F16.gguf` (optional, images) | 0.9 GB | [download](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/38bb39ee97821de2c9009abb7e93950eec396e66/mmproj-F16.gguf) |

The commands below assume the files live in `~/models/`.

## Run

**Server, tensor split with MTP and images:**

```
HIP_VISIBLE_DEVICES=0,1 LLAMA_CKPT_LAST_VERIFY=1 ./build-sub/bin/llama-server -m ~/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -md ~/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --spec-draft-n-max 2 --mmproj ~/models/mmproj-F16.gguf -ngl 999 -fa on -sm tensor -b 2048 -ub 512 -np 1 -c 100000 --lazy-mode on --jinja --host 0.0.0.0 --port 8080
```

- Do not pass `-ts` in tensor mode (an uneven split crashes one of the kernels).
- `-c 150000` fits with `-ub 512`; `-ub 1024` at that context runs out of VRAM while loading the drafter.
- `--spec-draft-n-max 2` is the measured best; 1 or 3 drafts per step are slower.
- Shorter answers with less thinking: `--chat-template-kwargs '{"reasoning_effort":"low"}'`.

**Server, layer split:** replace `-sm tensor` with `-sm layer -ts 1,1,1,1,1,1 -fit off` (`-c 131072` fits; 204800 does
not with six stages). Two stages fit the model, 256K context, the image projector and the drafter:

```
HIP_VISIBLE_DEVICES=0,1 LLAMA_CKPT_LAST_VERIFY=1 LLAMA_MTP_DRAFT_VOCAB=131072 ./build-sub/bin/llama-server -m ~/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --mmproj ~/models/mmproj-F16.gguf -md ~/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --spec-draft-n-max 2 -ngl 999 -fa on -fit off -sm layer -ts 1.30,1 -b 2048 -ub 320 -np 1 -c 262144 --lazy-mode on --jinja --host 0.0.0.0 --port 8080 -cram 4096
```

`-ub 512` prefills faster but does not fit in 64 GB of VRAM at this context. `LLAMA_MTP_DRAFT_VOCAB=131072` lets the
drafter propose only the first 131072 token ids (a smaller draft head, slightly faster; the output is still verified by
the full model).

**Benchmark:**

```
HIP_VISIBLE_DEVICES=0,1 ./build-sub/bin/llama-bench -m ~/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 999 -fa 1 -sm tensor -p 0 -n 128 -r 4
```

The first repetition is always slower; use the later ones. Run one test per process. In layer split `llama-bench`
separates the split values with `/` (`-ts 1/1/1/1/1/1`).

**Fast restarts with the weight keeper:** `tools/mi50/keeper.sh start`, then run with
`LLAMA_WEIGHT_KEEPER=/dev/shm/glmv-keeper LLAMA_LAZY_PREFETCH=0`; `tools/mi50/keeper.sh stop` frees the VRAM. Programs
that use it must use the same build and the same split.

## Power and temperature

The MI50 is passively cooled. At 178 W long generations can push the junction temperature to 100 C within minutes
unless the cards get a lot of air. 150 W is a good sustained setting; set the cap with
`sudo rocm-smi --setpoweroverdrive 150` (it resets on reboot). Writing a power-play table resets the cap too.

## Limitations

- Only gfx906 (MI50, MI60, Radeon VII class) is tuned and tested. Other GPUs may be slower than upstream or not work.
- The kernels are tuned for this one model and its quantization mix; other models use the regular llama.cpp paths.
- The PLE table (27 GB) does not fit in 30 GB of RAM together with everything else. New text needs about 16 random
  table reads per token (8K per 512-token prompt batch); a SATA SSD serves ~21K such reads per second, which caps
  prefill of new text near 1000 tokens/s of reads and costs a few percent in generation. More RAM or NVMe fixes it.
- With sparse attention at long context, the indexer's top-k orders ties by arrival (atomics), so replies at 12K+
  tokens can differ between runs or clock settings at wording level.

## Where the code lives

| Area | Files |
|---|---|
| HC, shared expert, router, GDN decode kernels | `ggml/src/ggml-cuda/hc-dec.cu`, `moe-f16.cu`, `shexp-dec.cu`, `topk-moe.cu`, `hc-persist.cu`, `gated_delta_net.cu`, `ssm-conv.cu`, `gdn-gnorm.cuh` |
| Routed-expert kernels (i-quants) | `ggml/src/ggml-cuda/moe-vec.cu`, `moe-iq*.cu`, `moe-iq.cuh`, `moe-vecq*.cu` |
| Quantized matvecs and prefill GEMM tiles | `gcn-q6k-dec.cu`, `gcn-kq-matvec.cu`, `mmvq.cu`, `gcn-q8-gemm.cu`, `gcn-f16-matvec.cu` |
| Sparse attention (QSA) | `getrows.cu`, `fattn-sparse-gcn.cu`, `top-k.cu`; host side `src/llama-memory-hybrid-idx.cpp` |
| Fusion matcher, graph capture, AllReduce | `ggml/src/ggml-cuda/ggml-cuda.cu`, `allreduce.cu` |
| Scheduler (stages, keep-alive, events), tensor-split meta backend | `ggml/src/ggml-backend.cpp`, `ggml-backend-meta.cpp` |
| Model graph | `src/models/qwen4exp.cpp` |
| MTP drafting | `common/speculative.cpp`, `tools/server/server-context.cpp` |
| Weight keeper | `src/llama-weight-keeper.cpp`, `tools/mi50/keeper.sh` |
| Kernel tests and perf cases | `tests/test-backend-ops.cpp` (e.g. `-o MUL_MAT`, `-o MOE_GLU_PAIR`, `-o SHEXP_DEC`, `-o HC_UP_PRE`) |
| Benchmark scripts | `tools/mi50/` |

## How to measure changes

- **Speed**: A/B both sides in one build through the environment switch, as interleaved pairs (A B A B ...), at the
  same power cap, with cards that start cool (below ~50 C junction); use the steady repetitions. Process-to-process noise
  is about 1-1.5 %, so a single pair cannot resolve changes below ~1 %: measure the kernel itself as well (rocprofv3
  kernel trace of the server or of a `test-backend-ops perf` case with `GGML_CUDA_DISABLE_GRAPHS=1`).
- **Correctness**: `test-backend-ops` for the touched op, then greedy output identity on fixed prompts with
  `llama-server` (temperature 0): md5 of the generated text before and after. A passing test does not prove the new
  kernel ran: check with its switch turned off.
- **Quality**, for anything that changes numerics: `llama-perplexity --kl-divergence-base` / `--kl-divergence`. The
  1-token decode path differs from the prefill path by KLD ~0.009 on its own, so changes at that level are rounding.
- `llama-bench` draws new random tokens for every repetition, so its prefill numbers include cold PLE table reads;
  its generation numbers replay the same tokens in every process.

## What decides speed on gfx906 (lessons)

- **Batch-1 decode is latency bound, not bandwidth bound.** A layer runs at ~2.5x its bandwidth floor. Each kernel
  costs one dependent memory round trip (~3-5 us under load) plus bytes / ~900 GB/s; a token has ~1000 kernels. The
  big streaming kernels (HC projections, LM head) already sit at their floor.
- **Merging dependent kernels does not recover the launch cost.** Kernels that run back to back in a graph already
  overlap ramp-down and ramp-up; a device counter, grid barrier or persistent per-layer kernel measured equal or slower
  (the dependent hand-off floor is ~2.6 us either way). What pays: removing dead work, removing memory traffic, and a
  "last block" epilogue that needs no waiting.
- **Occupancy is the most reliable lever left.** Several 2..4-token kernels ran at 1-2 waves per SIMD because of
  prefetch buffers or unrolling (q6_K matvec 135 VGPRs, iq3_s MoE gate/up 75, q4_K/q5_K matvec 90-102). Fewer items in
  flight per lane or less unrolling brought them to 3-6 waves per SIMD with the same arithmetic order and 10-30 %
  faster kernels. Check `-Rpass-analysis=kernel-resource-usage` for VGPRs, scratch and occupancy before measuring.
- **Limits that registers do not fix:** one-wave (64-thread) blocks are capped at 16 workgroups per CU (4 waves per
  SIMD); kernels with 15-30 KB of LDS per block are LDS-limited; very small grids (one wave per token) are pure latency.
- **Software pipelining usually loses** on kernels that already run several waves per SIMD (the double buffers cost
  waves). Always A/B instead of counting round trips.
- **Power cap**: at 150 W the cards sit at the cap while generating, so a saving in one kernel can partly turn into
  lower clocks elsewhere.
- **Remaining levers that change numerics** (not taken, quality decisions): HC weights in 8 bit (+2.4-2.9 %), a reduced
  drafter vocabulary (+1.6 %, `LLAMA_MTP_DRAFT_VOCAB`), INT8/BF16 AllReduce wires, rocBLAS-free GEMMs for the bf16 HC
  projections at prefill.

## Code conventions

- ASCII only in code and comments (`-`, `->`, `x`, `...`).
- Short comments that explain a non-obvious invariant or a measured choice (with its numbers), not what the code says.
- New behavior behind an environment switch with the old path still reachable, so every change can be A/B'd in one build.
- Prefer existing infrastructure over new subsystems; keep the per-element arithmetic order when a change must be
  bit-identical.

## License

MIT, see [LICENSE](../LICENSE).
