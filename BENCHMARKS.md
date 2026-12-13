# QMX Runtime Benchmarks & Quality Methodology

Verified performance, memory footprint, and perplexity measurements for **QMX Runtime v1.5.0** with reproducible commands (`tools/bench_suite.py`, `qmx`, `qmx-ppl`, `qmx-server`).

## 1. Testbed & Methodology

- **Host CPU:** AMD Ryzen 7 H 255 (8C/16T, AVX-512 VNNI / AVX2 / FMA / F16C)
- **Host OS:** Windows 10 IoT LTSC (native `x86_64-w64-mingw32-gcc -O3` Win64 binaries) & Linux / WSL2 (`gcc -std=c99 -O3`)
- **MCU Hardware:** Physical STM32F103C8T6 Blue Pill (ARM Cortex-M3 @ 72 MHz, 64 KB Flash, 20 KB SRAM, no FPU)
- **Protocol:** deterministic greedy decoding (`-t 0.0`), 1 warmup + 3 timed runs (median), separated `[Perf] prefill` and `decode` timings, bit-exact `step0_checksum` between RAM and Streaming modes.

```bash
python3 tools/bench_suite.py \
  --qmx-bin ./qmx --ppl-bin ./qmx-ppl \
  --models model_a.qmx model_b.qmx \
  --contexts 512 2048 4096 8192 \
  --kv fp16 --threads auto --stream-mb 256 \
  --ppl-file wiki.test.raw --ppl-ctx 512 --ppl-stride 256 --verify-crc
```

## 2. Bare-Metal MCU Zero-Copy XIP (`0-malloc / 0-stdio / 0-libm`)

| Target / Model | Parameters | Quant | Flash Image | SRAM / Heap | Live Speed |
| :--- | ---: | :--- | ---: | :--- | ---: |
| **STM32F103 Blue Pill (Live HW)** | `~24K` | `Q4_ROW32` QAT | **64.7 KB** (incl. firmware) | `0` heap / `0` FPU | **47.27 – 59.21 tok/s** |
| **Micro-Transformer (`test_xip_15k`)** | `15,456` | `Q4_SYM` + `Q8 KV` | **10.56 KB** | **6.50 KB** static arena | PASS (`0` libc/libm) |

## 3. 5-Model Native Win64 Matrix (`qmx_win64.exe`, FP16 KV)

| Model | Params | Quant Profile | Threads | RAM Decode (tok/s) | Stream Cap | Stream Decode (tok/s) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `TinyStories-260K` | 0.26M | `q4_r32` | 1 | **41,554** | 161.8 KB | **9,766** |
| `TinyStories-15M` | 15M | `q4_r32` | 4 | **5,444** | 1.39 MB | **23.6** |
| `SmolLM2-135M-Instruct` | 135M | `q4_r32` (`all`) | 4 | **521.92** | 32 MB | **60.44** |
| `Qwen2.5-0.5B-Instruct` | 0.50B | `q4_r32` (`lm4`) | 8 | **188.17 – 189.12** | 128 MB | **27.15** |
| `Phi-3-mini-4k-instruct` | 3.82B | `q4_r32` (`lm4`) | 8 | **26.09 – 26.24** | 256 MB | **2.40** |
| `Qwen3-4B` (`hyb-Q8`) | 4.02B | `q4_r32` + `Q8 emb` | 8 | **23.31 – 23.48** | - | - |
| `Qwen3-4B` (`lm4-Q4`) | 4.02B | `q4_r32` | 8 | **24.77 – 25.19** | 256 MB (ext4) | **7.53** |
| `Gemma-4-E2B-it` (`v1.2`, PLE) | 4.6B (2.3B eff.) | `q4_r32` + `Q8 PLE proj` | 8 | **38.25 – 38.41** | 256 MB (Win64) | **10.16** |

### Head-to-Head vs `llama.cpp 2.80.1` (`Qwen3-4B`, Win64, 8 threads, ctx=1024, FP16 KV)

| Engine & Quant | File Size | ISA | Prefill (tok/s) | Decode (tok/s) | Eff. DRAM |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `llama.cpp 2.80.1` (`Q4_K_M`) | 2.326 GiB | `AVX2` | **64.94** | 20.49 | 47.7 GiB/s |
| `QMX` (`hyb-Q8` emb/head, `Q4_ROW32`) | 2.293 GiB | `AVX2` | 56.54 | **21.73** | 49.8 GiB/s |
| `QMX` (`hyb-Q8` emb/head, `Q4_ROW32`) | 2.293 GiB | `AVX-512` | 60.78 | **22.68** | 52.0 GiB/s |
| `QMX` (`lm4-Q4`, `--lm-head-quant`) | 2.112 GiB | `AVX2` | 61.12 | **23.73** | 50.1 GiB/s |

## 4. ZMM/YMM Batch GEMM Prefill (`Phi-3-mini-3.8B`, `-j 8`, `--kv16`, 128-tok prompt)

| Backend | Prefill Batch GEMM | Gain vs Pre-Batch | Decode (tok/s) | Step0 Checksum |
| :--- | ---: | ---: | ---: | ---: |
| `AVX-512` (`B=8`/`B=4` ZMM) | **101.61 tok/s** (~126.6 steady) | **+64.7%** | **26.09** | `2483.347656` |
| `AVX2` (`B=4` YMM) | **71.18 tok/s** | **+25.6%** | **25.79** | `2488.346680` |

## 5. WikiText-2 Perplexity Validation (`qmx-ppl`, `wiki.test.raw`)

Measured on standard `wiki.test.raw` (WSL2 Linux, 8 threads, batched `qmx_forward_batch_cb`):

### 5.1. Sliding-Window Perplexity (`ctx=512`, `stride=256`, `AVX-512`, `FP16 KV`)

| Model | Quant | Chunks / Scored Tokens | Avg NLL | Perplexity (PPL) | Eval Speed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `Q4_ROW32` | 32 / 8,447 | 3.2977 | **27.0495 ± 0.9748** | **545.00 tok/s** |
| `Qwen3-4B` | `Q4_ROW32` | 16 / 4,351 | 2.7285 | **15.3096 ± 0.7980** | **96.03 tok/s** |

### 5.2. KV-Cache Precision Impact (`Qwen2.5-0.5B`, `Q4_ROW32`, 64 chunks, `ctx=512`, `stride=512`, 32,704 tokens)

| KV-Cache Mode | Memory vs FP32 | Avg NLL | Perplexity (PPL) | Delta vs FP32 | Eval Speed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `FP32` (default) | 1.0× | 3.3011 | **27.1418 ± 0.5141** | baseline | 420.14 tok/s (`AVX-512`) |
| `FP16` (`--kv16`) | **0.5×** | 3.3013 | **27.1490 ± 0.5143** | **+0.0072 (+0.027%)** | 353.78 tok/s (`AVX2`) |
| `INT8` (`--kv8`) | **0.25×** | 3.3619 | **28.8439 ± 0.5572** | +1.7021 (+6.27%) | 391.32 tok/s (`AVX-512`) |

```bash
# Reproduce WikiText-2 PPL locally
./qmx-ppl -m qwen25_05b_q4_r32.qmx -f wiki.test.raw -c 512 --stride 256 --chunks 32 --kv16 -b avx512 -j auto -q
./qmx-ppl -m qwen3_4b_q4_r32.qmx   -f wiki.test.raw -c 512 --stride 256 --chunks 16 --kv16 -b avx512 -j auto -q
```

## 6. `qmx-server` — Prefix KV-Cache Reuse & `json_grammar` Overhead

Measured on `qwen25_05b_q4_r32.qmx` (`AVX-512`, `-j 8`, `--kv16`, `-c 1024`, ChatML auto-detected, 151,936-token vocab):

| Scenario | Cached / New Prompt Tok | Elapsed (ms) | Takeaway |
| :--- | :--- | ---: | :--- |
| Plain warm request (17 prefill + 18 decode) | `0 / 17` | **155.59** | Server loop baseline |
| `json_object` before prefilter (152K vocab) | `0 / 17` | 204.48 | PDA overhead ~53.5 ms (~3.0 ms/tok) |
| `json_object` with 256-bit prefilter (`e365e3d`) | `0 / 17` | **180.60** | Overhead cut in half: ~25.0 ms (~1.39 ms/tok) |
| Prefix KV Reuse — Turn 0 (cold system prompt) | `0 / 367` | 2,724.81 | Full 367-tok prefill + cold mmap |
| Prefix KV Reuse — Turn 1 (repeated prefix) | `366 / 1` | **21.82** | **>100× TTFT speedup** |
| Prefix KV Reuse — Turn 2 (multi-turn dialog) | `369 / 15` | **68.70** | Reuses system prompt + previous assistant reply |

## 7. Gemma 4 E2B-it (`.qmx v1.2`: `p-RoPE` + Shared KV + Streamed PLE)

Verified on official `ggml-org/gemma-4-E2B-it-GGUF` packed to `gemma4_e2b_q4_r32.qmx` (`2.45 GiB`, 35 layers, 20 shared-KV layers, `ple_emb` `262,144 × 8,960` = `1.17 GB`, `Q4_ROW32` with `Q8_ROW32` on `ple_proj` & `ple_inp_gate`, native Win64 `qmx_win64.exe`, 8 threads, `--kv16`):

| Mode | Backend | Runtime Arena / Pinned RAM | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **RAM** (`-j 8 --kv16`) | `AVX-512` | **4.68 – 5.25 MB** arena | **89.93 – 97.35** | **38.25 – 38.41** | Shared KV cuts KV allocation across 20/35 layers |
| **STREAM** (`--max-ram 256`) | `AVX2` | **25.54 MB** arena / **230.4 MB** pinned | **78.85** | **10.16** | `1.17 GB` PLE table streamed 1 row (~5 KB) per token |
