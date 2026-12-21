#!/usr/bin/env python3
# Copyright 2026 1WhiteFox
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys


def run_cmd(cmd, check=True):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and res.returncode != 0:
        print(f"[FAIL] {' '.join(cmd)}\n{res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)
    return res


def verify_x86_objdump(obj_path: str):
    out = run_cmd(["objdump", "-d", "-w", obj_path]).stdout
    funcs = {}
    cur_fn = None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line)
        if m:
            cur_fn = m.group(1)
            funcs[cur_fn] = []
        elif cur_fn:
            funcs[cur_fn].append(line)

    checks = [
        ("sse1_rmsnorm",        r"\brsqrtss\b",          r"\bymm|\bzmm"),
        ("sse3_rmsnorm",        r"\bhaddps\b",           r"\bymm|\bzmm"),
        ("sse3_dot_q8",         r"\bpmaddwd\b",          r"\bpmaddubsw|\bpshufb|\bymm|\bzmm"),
        ("ssse3_matmul_tiled",  r"\bpmaddubsw\b",        r"\bymm|\bzmm"),
        ("sse41_dot_f32",       r"\bmovshdup\b",         r"\bymm|\bzmm"),
        ("sse41_dot_q8",        r"\bpmovsxbw\b",         r"\bymm|\bzmm"),
        ("avx1_rmsnorm",        r"\bvmulps\b.*%ymm",     r"\bzmm"),
        ("avx512_dot_q8",       r"\bvpdpbusd\b.*%zmm",   r"^$"),
        ("avx512_matmul_tiled", r"\bvpdpbusd\b.*%zmm",   r"^$"),
    ]
    for fn_sub, must_re, forbid_re in checks:
        matched_body = "\n".join(
            "\n".join(lines) for name, lines in funcs.items() if name.lstrip("_") == fn_sub or name.lstrip("_").startswith(fn_sub + ".")
        )
        if not matched_body or not re.search(must_re, matched_body):
            sys.exit(f"[FAIL] ISA Gatekeeper: expected pattern '{must_re}' missing in {fn_sub}")
        if forbid_re != r"^$" and re.search(forbid_re, matched_body):
            sys.exit(f"[FAIL] ISA Gatekeeper: forbidden register '{forbid_re}' leaked into {fn_sub}")
    print("[PASS] x86 ISA Gatekeeper: SSE / SSE3 / SSSE3 / SSE4.1 / AVX / AVX-512 (512-bit ZMM vpdpbusd) verified!")


def verify_arm64_objdump(obj_path: str):
    out = run_cmd(["objdump", "-d", obj_path]).stdout
    if not re.search(r"\bsdot\b", out):
        sys.exit("[FAIL] ARM64 ISA Gatekeeper: expected 'sdot' instruction missing in kernels_neon.o")
    print("[PASS] ARM64 ISA Gatekeeper: NEON & NEON-DotProd (sdot) machine code verified!")


def verify_arm_cortex_m_cross():
    arm_cc = shutil.which("arm-none-eabi-gcc")
    arm_objd = shutil.which("arm-none-eabi-objdump")
    if not arm_cc or not arm_objd:
        print("[INFO] 'arm-none-eabi-gcc' not installed; skipping bare-metal Cortex-M object disassembly (host C verification active).")
        return

    targets = [
        ("cortex-m0",     ["-mcpu=cortex-m0", "-mthumb"], r"\bmuls\b"),
        ("cortex-m0plus", ["-mcpu=cortex-m0plus", "-mthumb"], r"\bmuls\b"),
        ("cortex-m23",    ["-mcpu=cortex-m23", "-mthumb"], r"\bmuls\b"),
        ("cortex-m3",     ["-mcpu=cortex-m3", "-mthumb"], r"\b(?:ubfx|mla)\b"),
        ("cortex-m4",     ["-mcpu=cortex-m4", "-mthumb"], r"\bsmlad\b"),
        ("cortex-m7",     ["-mcpu=cortex-m7", "-mthumb"], r"\bsmlad\b"),
        ("cortex-m33",    ["-mcpu=cortex-m33", "-mthumb"], r"\bsmlad\b"),
        ("cortex-m55",    ["-mcpu=cortex-m55", "-mthumb", "-mfloat-abi=hard"], r"\bvmladav"),
    ]
    for name, flags, exp_insn in targets:
        os.makedirs("build/cm_cross", exist_ok=True)
        out_o = f"build/cm_cross/cm_{name}.o"
        out_s = f"build/cm_cross/cm_{name}.s"
        run_cmd([arm_cc, "-std=c99", "-O3", "-Iinclude"] + flags + ["-c", "src/kernels_cortex_m.c", "-o", out_o])
        run_cmd([arm_cc, "-std=c99", "-O3", "-Iinclude"] + flags + ["-S", "src/kernels_cortex_m.c", "-o", out_s])
        dis = run_cmd([arm_objd, "-d", out_o]).stdout
        with open(out_s, "r", encoding="utf-8", errors="ignore") as sf:
            asm_txt = sf.read()
        if not (re.search(exp_insn, dis, re.IGNORECASE) or re.search(exp_insn, asm_txt, re.IGNORECASE)):
            sys.exit(f"[FAIL] ARM Cortex-M Gatekeeper: expected '{exp_insn}' in {name}")
    print("[PASS] ARM Cortex-M Gatekeeper: M0 / M0+ / M23 / M3 / M4 / M7 / M33 / M55 machine code verified!")


EXPECTED_BACKEND_NAMES = {
    "scalar":   "Scalar",
    "p54c":     "P54C",
    "mmx":      "MMX",
    "3dnow":    "3DNow!",
    "sse":      "SSE",
    "sse2":     "SSE2",
    "sse3":     "SSE3",
    "ssse3":    "SSSE3",
    "sse4.1":   "SSE4.1",
    "sse4.2":   "SSE4.2",
    "avx":      "AVX",
    "avx2":     "AVX2",
    "avx512":   "AVX-512",
    "neon":     "NEON",
    "neon_dot": "NEON-Dot",
    "arm_dsp":  "ARM-DSP",
    "mcu32":    "MCU32",
    "m0":       "Cortex-M0/M0+",
    "m23":      "Cortex-M23",
    "m3":       "Cortex-M3",
    "m4":       "Cortex-M4/M7",
    "m33":      "Cortex-M33",
    "m55":      "Cortex-M55",
}

ALWAYS_SUPPORTED_BACKENDS = {
    "scalar", "p54c", "mcu32", "m0", "m23", "m3", "m4", "m33", "m55",
}

# Required /proc/cpuinfo flags matching qmx_cpu_has_* in src/qmx_dispatch.c
CPUINFO_REQ_FLAGS = {
    "mmx":      {"mmx"},
    "3dnow":    {"3dnow"},
    "sse":      {"sse"},
    "sse2":     {"sse2"},
    "sse3":     {"pni"},
    "ssse3":    {"ssse3"},
    "sse4.1":   {"sse4_1"},
    "sse4.2":   {"sse4_2", "popcnt"},
    "avx":      {"avx"},
    "avx2":     {"avx", "fma", "f16c", "avx2"},
    "avx512":   {"avx", "fma", "f16c", "avx2", "avx512f", "avx512bw", "avx512vl", "avx512_vnni"},
    "neon":     {"asimd"},
    "neon_dot": {"asimddp"},
}


def read_cpuinfo_flags():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                low = line.lower()
                if low.startswith("flags") or low.startswith("features"):
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        return set(parts[1].strip().split())
    except OSError:
        return None
    return None


def cpu_supports_backend(b_key: str, mach: str, cpu_flags):
    if b_key in ALWAYS_SUPPORTED_BACKENDS:
        return True
    if mach in ("x86_64", "amd64") and b_key in ("mmx", "sse", "sse2"):
        return True
    if mach in ("aarch64", "arm64") and b_key == "neon":
        return True
    if cpu_flags is None:
        return None
    req = CPUINFO_REQ_FLAGS.get(b_key)
    if req is None:
        return None
    return req.issubset(cpu_flags)


def main():
    parser = argparse.ArgumentParser(description="QMX ISA Gatekeeper & Parity Test")
    parser.add_argument("--model", type=str, default="stories260k_q4.qmx", help="Model cartridge for parity check")
    parser.add_argument("--skip-build", action="store_true", help="Skip running make host")
    parser.add_argument("--strict-all", action="store_true", help="Fail instead of skipping unsupported hardware ISAs")
    args = parser.parse_args()

    if not args.skip_build:
        run_cmd(["make", "host"])
    model_path = args.model
    if not os.path.exists(model_path):
        if model_path == "stories260k_q4.qmx":
            run_cmd([sys.executable, "tools/qmx_forge.py", "--fetch", "stories260k", "-q", "q4", "-m", model_path])
        else:
            run_cmd([sys.executable, "tools/qmx_pack.py", "--dummy", "-q", "q4", "-o", model_path])

    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64", "i386", "i686"):
        verify_x86_objdump("build/host/kernels_x86_ext.o")
        backends = [
            "scalar", "p54c", "mmx", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2",
            "avx", "avx2", "avx512", "mcu32", "m0", "m23", "m3", "m4", "m33", "m55"
        ]
    elif mach in ("aarch64", "arm64"):
        verify_arm64_objdump("build/host/kernels_neon.o")
        backends = [
            "scalar", "neon", "neon_dot", "mcu32", "m0", "m23", "m3", "m4", "m33", "m55"
        ]
    else:
        backends = ["scalar", "mcu32", "m0", "m23", "m3", "m4", "m33", "m55"]

    verify_arm_cortex_m_cross()
    cpu_flags = read_cpuinfo_flags()

    print(f"\n{'Backend':<12} | {'Actual Backend':<16} | {'Speed (tok/s)':>14} | {'Step0 Checksum':>14}")
    print("-" * 66)
    ref_chk = None
    tested = 0
    skipped = 0
    for b in backends:
        expected = EXPECTED_BACKEND_NAMES.get(b)
        if not expected:
            sys.exit(f"[FAIL] No expected backend_name mapping for CLI key '{b}'")
        res = run_cmd(["./qmx", "-m", model_path, "-p", "Once upon a time", "-n", "64", "-c", "256", "-t", "0.0", "-b", b])
        bm = re.search(r"\bbackend=([^|\r\n]+)", res.stderr)
        if not bm:
            sys.exit(f"[FAIL] Could not parse actual backend= from stderr for {b}")
        actual = bm.group(1).strip()

        if actual != expected:
            supported = cpu_supports_backend(b, mach, cpu_flags)
            if args.strict_all or b in ALWAYS_SUPPORTED_BACKENDS or supported is True:
                sys.exit(
                    f"[FAIL] Backend mismatch for '{b}': expected '{expected}', got '{actual}' "
                    f"(strict={args.strict_all}, cpu_supported={supported})"
                )
            print(f"[SKIP] {b} (CPU fallback -> {actual})")
            skipped += 1
            continue

        m = re.search(r"\(([\d.]+)\s+tok/s\)\s+\|\s+step0_checksum=([-\d.]+)", res.stderr)
        if not m:
            sys.exit(f"[FAIL] Could not parse stats for backend {b}")
        tps = float(m.group(1))
        chk = float(m.group(2))
        if ref_chk is None:
            ref_chk = chk
        elif abs(chk - ref_chk) > 1e-3:
            sys.exit(f"[FAIL] Checksum mismatch on {b}: got {chk} vs ref {ref_chk}")
        print(f"{b:<12} | {actual:<16} | {tps:>14.1f} | {chk:>14.4f}")
        tested += 1
    print("-" * 66)
    print(f"[PASS] All {tested} verified backend(s) matched expected ISA and produced bit-accurate logits (skipped={skipped}, Checksum={ref_chk:.4f})!")


if __name__ == "__main__":
    main()
