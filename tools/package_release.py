#!/usr/bin/env python3
"""Package ready-to-run QMX Runtime archives for testers (zero-compile experience)."""
import argparse
import os
import shutil
import tarfile
import tempfile
import zipfile

README_TESTERS = """QMX Runtime — Quickstart for Testers
====================================

1. Положите любой картридж *.qmx (например, qwen25_05b_q4_r32.qmx) в эту папку.
2. Запустите графический Web UI:
   - Windows: двойной клик по start_webui.bat (откроется http://127.0.0.1:8080/)
   - Linux/macOS: ./start_webui.sh
3. Откройте вкладку «Тест железа (Diagnostics)» -> «Запустить тест» -> «Копировать отчёт»
   и отправьте результат разработчику.

CLI-режим (опционально):
  qmx -m model.qmx -p "Hello" -n 64 --kv16 -j auto
  qmx-term -m model.qmx --kv16 --ru
  qmx-server -m model.qmx --port 8080 -c 2048 --kv16
"""

WIN_BAT = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "MODEL=%~1"
if "%MODEL%"=="" (
    for %%f in (*.qmx) do (
        set "MODEL=%%f"
        goto :found
    )
)
:found
if "%MODEL%"=="" (
    echo [QMX] Положите файл модели .qmx в эту папку и запустите start_webui.bat снова.
    echo [QMX] Place any .qmx cartridge in this folder and run start_webui.bat again.
    pause
    exit /b 1
)
echo [QMX] Starting Web UI for %MODEL% on http://127.0.0.1:8080/
start "" http://127.0.0.1:8080/
qmx-server.exe -m "%MODEL%" --host 127.0.0.1 --port 8080 -c 2048 --kv16
pause
"""

UNIX_SH = """#!/usr/bin/env sh
set -e
case "$(uname -s 2>/dev/null || echo unknown)" in
    MINGW*|MSYS*|CYGWIN*)
        echo "[QMX] Это сборка для Linux. На Windows скачайте qmx-win64-x86_64.zip и запустите start_webui.bat."
        exit 1
        ;;
esac
cd "$(dirname "$0")"
MODEL="$1"
if [ -z "$MODEL" ]; then
    for f in *.qmx; do
        if [ -f "$f" ]; then
            MODEL="$f"
            break
        fi
    done
fi
if [ -z "$MODEL" ]; then
    echo "[QMX] Положите файл модели .qmx в эту папку и запустите ./start_webui.sh снова."
    exit 1
fi
echo "[QMX] Starting Web UI for $MODEL on http://127.0.0.1:8080/"
if command -v xdg-open >/dev/null 2>&1; then
    (sleep 1 && xdg-open http://127.0.0.1:8080/ >/dev/null 2>&1) &
elif command -v open >/dev/null 2>&1; then
    (sleep 1 && open http://127.0.0.1:8080/ >/dev/null 2>&1) &
fi
exec ./qmx-server -m "$MODEL" --host 127.0.0.1 --port 8080 -c 2048 --kv16
"""


def main():
    p = argparse.ArgumentParser(description="Package QMX release bundle for testers")
    p.add_argument("--platform", choices=["win64", "linux", "retro"], required=True)
    p.add_argument("--out", required=True, help="Output archive path (.zip or .tar.gz)")
    p.add_argument("--bin", action="append", default=[], help="src[:dst_name] binary pairs")
    p.add_argument("--plugins-dir", default="", help="Optional directory with .so/.dll plugins")
    args = p.parse_args()

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    root_name = os.path.basename(out_path)
    for suf in (".tar.gz", ".zip"):
        if root_name.endswith(suf):
            root_name = root_name[: -len(suf)]

    with tempfile.TemporaryDirectory() as td:
        stage = os.path.join(td, root_name)
        os.makedirs(stage, exist_ok=True)

        for spec in args.bin:
            if ":" in spec:
                src, dst_name = spec.split(":", 1)
            else:
                src, dst_name = spec, os.path.basename(spec)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Missing binary: {src}")
            dst = os.path.join(stage, dst_name)
            shutil.copy2(src, dst)
            if args.platform == "linux":
                os.chmod(dst, 0o755)

        if args.plugins_dir and os.path.isdir(args.plugins_dir):
            pdir = os.path.join(stage, "plugins")
            os.makedirs(pdir, exist_ok=True)
            for fn in sorted(os.listdir(args.plugins_dir)):
                if fn.endswith((".so", ".dll", ".dylib")):
                    shutil.copy2(os.path.join(args.plugins_dir, fn), os.path.join(pdir, fn))

        for extra in ("qmx_profiles.ini.example", "LICENSE"):
            if os.path.isfile(extra):
                shutil.copy2(extra, os.path.join(stage, extra))

        with open(os.path.join(stage, "README_TESTERS.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(README_TESTERS)

        if args.platform == "win64":
            with open(os.path.join(stage, "start_webui.bat"), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(WIN_BAT)
        elif args.platform == "linux":
            sh_path = os.path.join(stage, "start_webui.sh")
            with open(sh_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(UNIX_SH)
            os.chmod(sh_path, 0o755)

        if out_path.endswith(".zip"):
            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for base, _, files in os.walk(stage):
                    for fn in sorted(files):
                        full = os.path.join(base, fn)
                        zf.write(full, os.path.relpath(full, td))
        else:
            with tarfile.open(out_path, "w:gz") as tf:
                tf.add(stage, arcname=root_name)

    print(f"[OK] Packaged {out_path} ({os.path.getsize(out_path) / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
