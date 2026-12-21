#!/usr/bin/env python3
"""
Deterministic generator for apps/qmx-server/qmx_webui.h from webui.html.
Zero external dependencies; strict ISO C99 unsigned char array output.
Usage:
  python3 tools/embed_webui.py <input.html> <output.h>
  python3 tools/embed_webui.py --decode <input.h> <output.html>
"""

import re
import sys


def encode_html_to_header(html_bytes: bytes) -> str:
    lines = [
        "/* Auto-generated embedded offline Web UI for qmx-server (zero external deps) */",
        "#ifndef QMX_WEBUI_H",
        "#define QMX_WEBUI_H",
        "",
        "static const unsigned char g_qmx_webui_html[] = {",
    ]
    per_line = 16
    n = len(html_bytes)
    for i in range(0, n, per_line):
        chunk = html_bytes[i:i + per_line]
        hex_items = ", ".join(f"0x{b:02X}u" for b in chunk)
        lines.append(f"    {hex_items},")
    lines.append("    0x00u")
    lines.append("};")
    lines.append("")
    lines.append("#endif /* QMX_WEBUI_H */")
    lines.append("")
    return "\n".join(lines)


def decode_header_to_html(header_text: str) -> bytes:
    m = re.search(r"g_qmx_webui_html_len\s*=\s*(\d+)u?", header_text)
    hexes = re.findall(r"0x([0-9A-Fa-f]{2})u", header_text)
    raw = bytes(int(h, 16) for h in hexes)
    if m:
        expected_len = int(m.group(1))
        return raw[:expected_len]
    if raw and raw[-1] == 0:
        return raw[:-1]
    return raw


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--decode":
        src_h, dst_html = sys.argv[2], sys.argv[3]
        with open(src_h, "r", encoding="utf-8") as f:
            data = decode_header_to_html(f.read())
        with open(dst_html, "wb") as f:
            f.write(data)
        print(f"[OK] Decoded {src_h} -> {dst_html} ({len(data)} bytes)")
        return 0

    if len(sys.argv) == 3:
        src_html, dst_h = sys.argv[1], sys.argv[2]
        with open(src_html, "rb") as f:
            raw = f.read()
        out = encode_html_to_header(raw)
        with open(dst_h, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
        print(f"[OK] Embedded {src_html} ({len(raw)} bytes) -> {dst_h}")
        return 0

    sys.stderr.write("Usage: embed_webui.py <input.html> <output.h> | --decode <input.h> <output.html>\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
