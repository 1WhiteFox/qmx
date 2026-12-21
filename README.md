# qmx (Quantized Model eXchange)

[Русская версия](README_RU.md) · [Full Benchmarks](BENCHMARKS.md) · [License: Apache-2.0](LICENSE)

One pure-C99 inference engine with zero external dependencies that runs an LLM on a $2 2007 STM32 microcontroller (64 KB Flash, 20 KB SRAM, no FPU — hitting 47–59 tok/s with live hardware GPIO/ADC function calling), on 1990s Pentium / Win98 / MS-DOS retro machines, AND on modern AVX-512 / ARM64 laptops (running Qwen3-4B and Phi-3-mini faster than AVX2 llama.cpp on decode — complete with a built-in offline Web UI in a single binary).

Born as the ideological successor to Tunguzka-LLM (a retro Socket 7 inference experiment), qmx has grown into a unified C99 virtual machine, embeddable SDK, hardware-aligned .qmx v1.2 binary format, and lightweight OpenAI-compatible local studio.

## Why another LLM runtime?

Local LLM runtimes usually split into two extremes: massive multi-dependency frameworks built exclusively for modern workstations/servers, or toy single-purpose scripts. qmx asks a simple engineering question: how far can one clean, zero-dependency C99 core stretch when the container format, memory subsystem, and execution engine are designed from day one for both bare-metal silicon and modern SIMD?

What is inside:

* **The .qmx v1.2 Cartridge Format** — 64-bit payload and tokenizer offsets (addressing up to 256 TB), extensible TLV extensions (MoE, heterogeneous layers, dual RoPE, Gemma 4 PLE), end-to-end IEEE CRC32 verification, hardware-aligned Tile-Major 16x32 layout (mapping cleanly to AVX-512/AVX2/NEON, 32-bit Cortex-M loops, and GPU warps), 6 quantization profiles (from 1-bit Binary and 1.58-bit BitNet up to Q4_ROW32 / Q8_ROW32), an embedded O(N log N) BPE tokenizer, and a compact Layer Recipe VM bytecode (17 opcodes with automatic peephole fusion).

* **Three Memory Modes in One Codebase:**

  * **RAM / mmap** — full-speed resident execution on desktops, laptops, and phones.

  * **Zero-Copy XIP from Flash/ROM** — true 0-malloc, 0-stdio, 0-libm execution using an external static arena (a 15.5K micro-model fits in 10.56 KB Flash and 6.50 KB SRAM).

  * **Double-Buffer Streaming (QmxReader)** — adaptive chunked weight streaming from disk, SPI Flash, or even over HTTP Range while generating. Runs 4B models inside a strict 256 MB RAM cap.

* **23 ISA Backends with Auto-Detection & Runtime Auto-Tuner:** Scalar C99, Intel Pentium P54C, MMX, AMD K6-2 3DNow!, SSE through SSE4.2, AVX, AVX2 (FMA3/F16C), AVX-512 VNNI, ARM NEON, ARMv8.2-A NEON-DotProd (SDOT), ARM-DSP, MCU32, and Cortex-M0 through Cortex-M55. Every backend is verified for bit-accurate parity.

* **Four Ready-to-Use Apps + Embedded Offline Web UI:**

  * **qmx-server** — zero-dependency OpenAI-compatible HTTP server (/v1/chat/completions, SSE streaming, Prefix KV-Cache Reuse for 100x+ TTFT speedup, strict JSON mode) with an embedded offline Web UI (`apps/qmx-server/webui.html` -> `qmx_webui.h`): streaming chat with collapsible `<think>` reasoning blocks, GFM Markdown tables/code rendering, QVX Burst controls with graceful CPU fallback, live telemetry badges, and a 1-click Hardware Diagnostics tab.

  * **qmx** — fast CLI runner with auto-tuned threads and INI profiles.

  * **qmx-term** — adaptive UTF-8 terminal UI (plus classic 80x25 retro mode for MS-DOS and Windows 98).

  * **qmx-ppl** — batched perplexity evaluator for WikiText-2 and custom corpora.

* **Modular Plugin System (Plugin ABI v1.2):** supports both dynamic .so/.dll loading and zero-malloc static linking. Ships with an RFC 8259 JSON grammar sampler with a 256-bit first-byte prefilter (json_grammar), a zero-dep HTTP/1.1 Range streaming reader (http_reader), a layer profiler, a token ban filter, and the hardware-agnostic Accelerator Plugin ABI v1.2 (include/qmx_accel.h) powering the companion **QVX** GPU engine (`../qvx/`) with zero graphics dependencies in the QMX core.

* **Pure-NumPy Packer (No PyTorch Required):** tools/qmx_pack.py converts HuggingFace SafeTensors (F32/F16/BF16), GGUF v2/v3, and llama2.c checkpoints directly into .qmx, supporting --imatrix importance calibration and independent --lm-head-quant. tools/qmx_forge.py can also glue a runtime binary and a .qmx cartridge into a single-click standalone executable.

## Quick Start for Testers (Zero Compilation)

Want to try qmx or benchmark your own hardware right away without touching a compiler?

* Download a prebuilt tester bundle from GitHub Releases (qmx-win64-x86_64.zip for Windows, qmx-linux-x86_64.tar.gz for Linux x64, qmx-linux-arm64.tar.gz for Raspberry Pi / Orange Pi / ARM64, or qmx-retro-win98-i586.zip for retro PCs).

* Drop any .qmx cartridge (for example, Qwen2.5-0.5B or Qwen3-4B) into the extracted folder.

* Launch the local studio:

  * **Windows:** double-click start_webui.bat — your browser opens automatically at http://127.0.0.1:8080/.

  * **Linux:** run ./start_webui.sh.

* Open the **Diagnostics** tab -> click **Run Test** -> **Copy Report** to verify numerical parity (`step0_checksum`) and measure Prefill/Decode speed on your CPU. Full GGUF import (`Q2_K`–`Q8_K`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, `IQ4_NL`/`IQ4_XS`, Unsloth `UD-*`) and DeepSeek-R1 `<think>` templates are built into `tools/qmx_pack.py`.

## Performance & Footprint Highlights

Measured on an AMD Ryzen 7 H 255 (Windows 10 x64, 8 threads, FP16 KV-cache) and a physical STM32F103C8T6 Blue Pill board @ 72 MHz:

| Model / Platform | Params / Quant | RAM Decode | Stream / XIP (RAM) | Highlight |
| :---- | :---- | :---- | :---- | :---- |
| STM32F103 Blue Pill (Live Hardware) | 24K / Q4_R32 QAT | 47.3 – 59.2 tok/s | 0 heap (64.7 KB Flash) | Cortex-M3 @ 72 MHz, no FPU, GPIO + ADC tools |
| MCU Micro-Model (test_xip_15k) | 15.5K / Q4_SYM | PASS (XIP) | 10.56 KB Flash / 6.50 KB SRAM | 0 malloc / 0 stdio / 0 libm |
| TinyStories-260K (Win64) | 0.26M / Q4_ROW32 | 41,554 tok/s | 9,766 tok/s (161.8 KB) | 3.3x lower RAM footprint |
| TinyStories-15M (SIMD FP16) | 15M / Q4_ROW32 | 5,444 tok/s | 23.6 tok/s (1.39 MB) | 1.41 MB arena, FlashAttention |
| SmolLM2-135M-Instruct | 135M / Q4_ROW32 | 521.9 tok/s | 60.4 tok/s (32 MB) | Bit-exact RAM vs Stream parity |
| Qwen2.5-0.5B-Instruct | 0.50B / Q4_ROW32 | 188.2 – 189.1 tok/s | 27.15 tok/s (128 MB) | GQA 7:1 + QKV Bias, EN/RU |
| Phi-3-mini-4k-instruct | 3.82B / Q4_ROW32 | 26.1 – 26.2 tok/s | 2.40 tok/s (256 MB) | 101.6 tok/s Prefill |
| Qwen3-4B (Win64) | 4.02B / Q4_ROW32 | 23.5 – 25.2 tok/s | 7.53 tok/s (256 MB) | Faster than AVX2 llama.cpp (20.49 tok/s) on decode |

* **Prefix KV-Cache Reuse in qmx-server:** repeated system prompts (367 tokens, Qwen2.5-0.5B) drop from 2,724 ms to 21.8 ms — over 100x faster TTFT.

* **Full benchmark tables, exact flags, and head-to-head comparisons:** see [BENCHMARKS.md](BENCHMARKS.md).

## Building from Source & Packing Models

No sprawling build systems — just a straightforward Makefile and pure C99:

```bash
# Build all 4 apps (qmx, qmx-term, qmx-ppl, qmx-server), shared plugins, and run 19 test suites + WebUI Markdown tests
make host plugins
make test

# Strict sanitizer sweep (ASan + UBSan + LSan + 1500+ mutation fuzzer) and 0-malloc MCU check
make test-san
make test-mcu-nomalloc

# Build and verify single-file SDK amalgamation (dist/qmx.h + dist/qmx.c)
make test-amalgamate

# Optional cross-builds
make win64
make win98
make dos-multi
make android-arm64
```

Convert models to .qmx using only Python 3 + NumPy:

```bash
# Quick test: fetch and pack TinyStories-260K
python3 tools/qmx_forge.py --fetch stories260k -q q4_r32 -m stories260k.qmx

# Convert from HuggingFace (local directory or repo ID) with compact lm_head
python3 tools/qmx_pack.py --hf Qwen/Qwen3-4B -o qwen3_4b.qmx -q q4_r32 --lm-head-quant q4_r32

# Direct GGUF v2/v3 import with --imatrix calibration
python3 tools/qmx_pack.py --gguf model.gguf --imatrix imatrix.dat -q q4_r32 -o model.qmx
```

Run from the terminal:

```bash
# Local Web Studio + OpenAI API server (auto-selects .qmx in current folder if -m is omitted)
./qmx-server -m qwen3_4b.qmx --port 8080 -c 2048 --kv16

# Fast CLI inference with CRC32 verification
./qmx -m qwen3_4b.qmx -p "Explain RoPE in three sentences." -n 128 --kv16 --verify-crc

# Low-RAM streaming (4B model inside a strict 256 MB cap)
./qmx -m qwen3_4b.qmx -p "Hello" -n 64 -j 8 --kv16 --stream --max-ram 256

# Interactive terminal UI (adaptive UTF-8 / retro 80x25)
./qmx-term -m qwen25_05b_q4_r32.qmx --kv16

# Batched perplexity evaluation
./qmx-ppl -m qwen25_05b_q4_r32.qmx -f wikitext2.txt -c 512 --kv16

# Attach the QVX GPU accelerator plugin (Plugin ABI v1.2) or run multi-device Burst mode (auto CPU fallback if absent)
./qmx -m test_q4.qmx -p "Hello" --burst pipe --burst-chunk 2 --devices "vulkan:0=1+cpu_ref:0=1"
```

## Embedding the C99 SDK

Link libqmx.a or drop the amalgamated dist/qmx.h + dist/qmx.c pair (generated via make amalgamate) straight into your C/C++ project.

* Non-blocking step-by-step API (qmx_step()) and custom QmxReader example: [`examples/minimal_step.c`](examples/minimal_step.c).

* Zero-heap (0-malloc / 0-stdio / 0-libm) Flash/ROM XIP example: [`tests/test_xip_15k.c`](tests/test_xip_15k.c).

## What's Next

v1.6.0 is out in the unified **QMX + QVX** monorepo with the extensible `.qmx v1.2` TLV cartridge format, sparse MoE (`Mixtral`, `Qwen2/3-MoE`, `OLMoE`), full **Gemma 4** support (`E2B` / `E4B` / `12B` / `31B`: proportional `p-RoPE`, `k_eq_v`, `v_norm`, Shared KV, Double-Wide MLP, row-streamed Per-Layer Embeddings, and `<|turn>` chat template), streaming GFM Markdown tables in the Web UI, and the companion **QVX** GPU/Burst compute engine (`../qvx/`: Vulkan 1.0–1.3 DP4A/subgroups, Direct3D 11 `cs_5_0`, OpenCL 1.1/1.2, and multi-device Pipe/Split Burst orchestration) plugged in via Plugin ABI v1.2 without adding a single graphics dependency to the QMX core. Next up: expanding QVX into legacy fragment-shader GPUs (OpenGL 2.1 / GLES 2.0 / D3D9) and mobile/embedded ARM GPUs.

## Disclaimer & AI Disclosure

I come from a non-CS background (Business Informatics / BI & BA), but I have always been passionate about hardware, and qmx is strictly a hobby and research playground built in my free time. The code is provided AS-IS, with no warranties or ongoing support commitments.

AI usage: The overarching idea (continuing Tunguzka-LLM), runtime architecture, .qmx format, streaming/XIP design, engineering direction, and real-hardware testing are mine, while AI wrote most of the C99, SIMD/assembly, and Python implementation under my direction, review, and sanitizer/test verification.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
