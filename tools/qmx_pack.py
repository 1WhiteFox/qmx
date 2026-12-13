#!/usr/bin/env python3
# Copyright 2026 1WhiteFox
# SPDX-License-Identifier: Apache-2.0
"""
QMX Forge Packer v1.1a
Converts HuggingFace SafeTensors (LLaMA, SmolLM, BitNet b1.58, Qwen-2/3, Gemma-2/3, Phi-3/4),
Karpathy llama2.c .bin checkpoints, or synthetic test models into hardware-aligned
.qmx v1.1 cartridges with 64-bit streaming payload writes, Tile-Major 16x32 layout,
per-tile FP32 or per-row FP16 scales, sorted 32-bit BPE merge tables, and Layer Recipe VM bytecode.
"""

import argparse
import gc
import json
import math
import os
import struct
import sys
import zlib
import numpy as np

QMX_MAGIC = 0x31584D51           # "QMX1"
QMX_TOKENIZER_MAGIC = 0x4E4B4F54 # "TOKN"
QMX_VERSION_1_0 = 0x0100
QMX_VERSION_1_1 = 0x0101
QMX_VERSION_1_2 = 0x0102
QMX_VERSION = QMX_VERSION_1_2
QMX_PACKER_VER = "1.5.1"

QMX_EXT_FLAG_CRITICAL = 1 << 0
QMX_TAG_END           = 0x0000
QMX_TAG_RECIPE_TABLE  = 0x0001
QMX_TAG_LAYER_DESC    = 0x0002
QMX_TAG_ROPE_PROFILES = 0x0003
QMX_TAG_MOE_CONFIG    = 0x0004
QMX_TAG_PLE_CONFIG    = 0x0005
QMX_TAG_MODEL_META    = 0x0010

EXT_TAG_NAMES = {
    QMX_TAG_RECIPE_TABLE:  "RECIPE_TABLE",
    QMX_TAG_LAYER_DESC:    "LAYER_DESC",
    QMX_TAG_ROPE_PROFILES: "ROPE_PROFILES",
    QMX_TAG_MOE_CONFIG:    "MOE_CONFIG",
    QMX_TAG_PLE_CONFIG:    "PLE_CONFIG",
    QMX_TAG_MODEL_META:    "MODEL_META",
}

CACHE_ALIGN = 64
SECTOR_ALIGN = 512
PAGE_ALIGN = 4096

TILE_ROWS = 16
TILE_COLS = 32

# Global cartridge flags
QMX_FLAG_TILE_MAJOR        = 1 << 0
QMX_FLAG_SHARED_CLASSIFIER = 1 << 1
QMX_FLAG_ROPE_SPLIT_HALF   = 1 << 2
QMX_FLAG_LLAMA3_ROPE_SCALE = 1 << 3
QMX_FLAG_HAS_BIAS          = 1 << 4
QMX_FLAG_LOGIT_SOFTCAP     = 1 << 5
QMX_FLAG_COMPACT_ALIGN     = 1 << 6
QMX_FLAG_ATTN_SOFTCAP      = 1 << 7

# Quantization profiles
QMX_QUANT_BINARY_1BIT = 0x01
QMX_QUANT_TERNARY_158 = 0x02
QMX_QUANT_Q4_SYM      = 0x03
QMX_QUANT_Q8_SYM      = 0x04
QMX_QUANT_FP32        = 0x05
QMX_QUANT_Q4_ROW32    = 0x06
QMX_QUANT_Q8_ROW32    = 0x07

QMX_ROPE_SCALE_NONE   = 0
QMX_ROPE_SCALE_LINEAR = 1
QMX_ROPE_SCALE_LLAMA3 = 2
QMX_ROPE_SCALE_YARN   = 3

QUANT_NAMES = {
    QMX_QUANT_BINARY_1BIT: "1.0-bit Binary (64B/tile)",
    QMX_QUANT_TERNARY_158: "1.58-bit Ternary (128B/tile)",
    QMX_QUANT_Q4_SYM:      "4-bit Symmetric Q4 (256B/tile)",
    QMX_QUANT_Q8_SYM:      "8-bit Symmetric Q8 (512B/tile)",
    QMX_QUANT_FP32:        "32-bit Float (Vector)",
    QMX_QUANT_Q4_ROW32:    "4-bit Row-Scaled Q4_R32 (256B + 16xF16/tile)",
    QMX_QUANT_Q8_ROW32:    "8-bit Row-Scaled Q8_R32 (512B + 16xF16/tile)",
}

# Memory retention tiers
QMX_PIN_CRITICAL     = 0x00
QMX_PIN_LATENCY_SENS = 0x01
QMX_PIN_STREAM_ONLY  = 0x02

# Layer Recipe VM Opcodes
QMX_OP_NOP          = 0x00
QMX_OP_RMSNORM      = 0x01
QMX_OP_SUBNORM      = 0x02
QMX_OP_QUANT_ACT    = 0x03
QMX_OP_MATMUL       = 0x04
QMX_OP_MATMUL_ADD   = 0x05
QMX_OP_ADD_BIAS     = 0x06
QMX_OP_ROPE         = 0x07
QMX_OP_ATTN         = 0x08
QMX_OP_SWIGLU       = 0x09
QMX_OP_GEGLU        = 0x0A
QMX_OP_RELU2        = 0x0B
QMX_OP_RESIDUAL_ADD = 0x0C
QMX_OP_LAYERNORM    = 0x0D
QMX_OP_QK_NORM      = 0x0E
QMX_OP_SCALE_MUL    = 0x0F
QMX_OP_SILU         = 0x10
QMX_OP_MOE_FFN      = 0x11
QMX_OP_PLE_MIX      = 0x12

QMX_MOE_FLAG_NORM_TOPK    = 1 << 0
QMX_MOE_FLAG_SIGMOID_GATE = 1 << 1
QMX_MOE_FLAG_HAS_SHARED   = 1 << 2
QMX_MOE_ACT_SWIGLU        = 0
QMX_MOE_ACT_GEGLU         = 1
QMX_MOE_ACT_RELU2         = 2

OPCODE_NAMES = {
    QMX_OP_NOP:          "NOP",
    QMX_OP_RMSNORM:      "RMSNORM",
    QMX_OP_SUBNORM:      "SUBNORM",
    QMX_OP_QUANT_ACT:    "QUANT_ACT",
    QMX_OP_MATMUL:       "MATMUL",
    QMX_OP_MATMUL_ADD:   "MATMUL_ADD",
    QMX_OP_ADD_BIAS:     "ADD_BIAS",
    QMX_OP_ROPE:         "ROPE",
    QMX_OP_ATTN:         "ATTN",
    QMX_OP_SWIGLU:       "SWIGLU",
    QMX_OP_GEGLU:        "GEGLU",
    QMX_OP_RELU2:        "RELU2",
    QMX_OP_RESIDUAL_ADD: "RESIDUAL_ADD",
    QMX_OP_LAYERNORM:    "LAYERNORM",
    QMX_OP_QK_NORM:      "QK_NORM",
    QMX_OP_SCALE_MUL:    "SCALE_MUL",
    QMX_OP_SILU:         "SILU",
    QMX_OP_MOE_FFN:      "MOE_FFN",
    QMX_OP_PLE_MIX:      "PLE_MIX",
}

# Arena slots
BUF_X       = 0
BUF_XB      = 1
BUF_XB2     = 2
BUF_Q       = 3
BUF_K       = 4
BUF_V       = 5
BUF_HB_GATE = 6
BUF_HB_UP   = 7

# Standard Tensor IDs
TID_NONE           = 0xFFFF
TID_TOKEN_EMB      = 0x0001
TID_RMS_FINAL      = 0x0002
TID_LM_HEAD        = 0x0003
TID_RMS_FINAL_BIAS = 0x0004
TID_PLE_EMB        = 0x0005
TID_PLE_PROJ       = 0x0006
TID_PLE_PROJ_NORM  = 0x0007

TID_ATTN_NORM      = 0x0100
TID_ATTN_Q         = 0x0101
TID_ATTN_K         = 0x0102
TID_ATTN_V         = 0x0103
TID_ATTN_WO        = 0x0104
TID_ATTN_SUBNORM   = 0x0105
TID_ATTN_Q_BIAS    = 0x0106
TID_ATTN_K_BIAS    = 0x0107
TID_ATTN_V_BIAS    = 0x0108
TID_ATTN_O_BIAS    = 0x0109
TID_ATTN_NORM_BIAS = 0x010A
TID_ATTN_Q_NORM    = 0x010B
TID_ATTN_K_NORM    = 0x010C
TID_ATTN_POST_NORM = 0x010D

TID_FFN_NORM       = 0x0200
TID_FFN_GATE       = 0x0201
TID_FFN_UP         = 0x0202
TID_FFN_DOWN       = 0x0203
TID_FFN_SUBNORM    = 0x0204
TID_FFN_NORM_BIAS  = 0x0205
TID_FFN_POST_NORM  = 0x0206
TID_LAYER_SCALE    = 0x0207

TID_MOE_ROUTER      = 0x0300
TID_MOE_GATE        = 0x0301
TID_MOE_UP          = 0x0302
TID_MOE_DOWN        = 0x0303
TID_MOE_ROUTER_BIAS = 0x0304
TID_MOE_SH_GATE     = 0x0305
TID_MOE_SH_UP       = 0x0306
TID_MOE_SH_DOWN     = 0x0307

TID_PLE_INP_GATE    = 0x0310
TID_PLE_PROJ_OUT    = 0x0311
TID_PLE_POST_NORM   = 0x0312

HEADER_FMT = "<IHHIIIIIIIIIIIIIIHHHHffIIIHHffffBBHIBBHI"
DESC_FMT = "<32sHHBBHIIIIIHH"
EXT_CHUNK_FMT = "<HHI"
EXT_META_FMT = "<32s16sB15s"
EXT_MOE_FMT = "<HHIIHBBf12s"
EXT_ROPE_FMT = "<ffHBBH2s"
EXT_LDESC_FMT = "<BBHHHII"
EXT_RECIPE_FMT = "<HHI"
EXT_PLE_FMT = "<IIfffI8s"
QMX_SWA_INHERIT = 0xFFFFFFFF
QMX_ROPE_PROF_SPLIT_HALF = 1 << 0
QMX_ROPE_PROF_INTERLEAVED = 1 << 1
QMX_ROPE_PROF_PROPORTIONAL = 1 << 2
QMX_ROPE_FLAG_SPLIT_HALF = 1 << 0
QMX_ROPE_FLAG_Q_ONLY = 1 << 1
QMX_ATTN_FLAG_SCALE_1 = 1 << 0
assert struct.calcsize(HEADER_FMT) == 128
assert struct.calcsize(DESC_FMT) == 64
assert struct.calcsize(EXT_CHUNK_FMT) == 8
assert struct.calcsize(EXT_META_FMT) == 64
assert struct.calcsize(EXT_MOE_FMT) == 32
assert struct.calcsize(EXT_ROPE_FMT) == 16
assert struct.calcsize(EXT_LDESC_FMT) == 16
assert struct.calcsize(EXT_RECIPE_FMT) == 8
assert struct.calcsize(EXT_PLE_FMT) == 32


def pack_ple_config_tlv(ple_dim: int, ple_vocab_size: int, tok_scale: float,
                        proj_scale: float, mix_scale: float, flags: int = 0) -> bytes:
    return struct.pack(
        EXT_PLE_FMT,
        int(ple_dim),
        int(ple_vocab_size),
        float(tok_scale),
        float(proj_scale),
        float(mix_scale),
        int(flags),
        b"\x00" * 8,
    )


def pack_recipe_table_tlv(entries: list) -> bytes:
    buf = bytearray()
    for start, count in entries:
        buf.extend(struct.pack(EXT_RECIPE_FMT, int(start), int(count), 0))
    return bytes(buf)


def pack_rope_profiles_tlv(profiles: list) -> bytes:
    buf = bytearray()
    for p in profiles:
        buf.extend(struct.pack(
            EXT_ROPE_FMT,
            float(p.get("theta", 10000.0)),
            float(p.get("scale_factor", 1.0)),
            int(p.get("rotary_dim", 0)),
            int(p.get("scale_type", QMX_ROPE_SCALE_NONE)) & 0xFF,
            int(p.get("flags", 0)) & 0xFF,
            int(p.get("freq_dim", 0)),
            b"\x00" * 2,
        ))
    return bytes(buf)


def pack_layer_desc_tlv(descs: list) -> bytes:
    buf = bytearray()
    for d in descs:
        buf.extend(struct.pack(
            EXT_LDESC_FMT,
            int(d.get("recipe_id", 0)) & 0xFF,
            int(d.get("rope_profile_id", 0)) & 0xFF,
            int(d.get("kv_src_layer", 0xFFFF)) & 0xFFFF,
            int(d.get("head_dim", 0)) & 0xFFFF,
            int(d.get("num_kv_heads", 0)) & 0xFFFF,
            int(d.get("swa_window", QMX_SWA_INHERIT)) & 0xFFFFFFFF,
            int(d.get("layer_flags", 0)) & 0xFFFFFFFF,
        ))
    return bytes(buf)


def pack_moe_config_tlv(num_experts: int, top_k: int, expert_inter_dim: int,
                        shared_inter_dim: int = 0, first_moe_layer: int = 0,
                        act_type: int = QMX_MOE_ACT_SWIGLU, flags: int = QMX_MOE_FLAG_NORM_TOPK,
                        route_scale: float = 1.0) -> bytes:
    return struct.pack(
        EXT_MOE_FMT,
        int(num_experts),
        int(top_k),
        int(expert_inter_dim),
        int(shared_inter_dim),
        int(first_moe_layer),
        int(act_type) & 0xFF,
        int(flags) & 0xFF,
        float(route_scale),
        b"\x00" * 12,
    )


def pack_model_meta_tlv(arch_name: str, packer_ver: str = QMX_PACKER_VER, chat_hint: int = 0) -> bytes:
    a_raw = (arch_name or "unknown").encode("ascii", errors="ignore")[:31]
    v_raw = (packer_ver or "").encode("ascii", errors="ignore")[:15]
    return struct.pack(
        EXT_META_FMT,
        a_raw + b"\x00" * (32 - len(a_raw)),
        v_raw + b"\x00" * (16 - len(v_raw)),
        int(chat_hint) & 0xFF,
        b"\x00" * 15,
    )


def build_ext_section(chunks: list) -> bytes:
    if not chunks:
        return b""
    buf = bytearray()
    for tag, flags, payload in chunks:
        buf.extend(struct.pack(EXT_CHUNK_FMT, int(tag), int(flags), len(payload)))
        buf.extend(payload)
        rem8 = len(payload) % 8
        if rem8 != 0:
            buf.extend(b"\x00" * (8 - rem8))
    buf.extend(struct.pack(EXT_CHUNK_FMT, QMX_TAG_END, 0, 0))
    rem64 = len(buf) % CACHE_ALIGN
    if rem64 != 0:
        buf.extend(b"\x00" * (CACHE_ALIGN - rem64))
    return bytes(buf)


def align_up(val: int, alignment: int) -> int:
    rem = val % alignment
    return val if rem == 0 else val + (alignment - rem)


def pad_file(fp, alignment: int) -> int:
    pos = fp.tell()
    rem = pos % alignment
    if rem != 0:
        fp.write(b"\x00" * (alignment - rem))
        return pos + (alignment - rem)
    return pos


def _parse_imatrix_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        if "imatrix" in obj and isinstance(obj["imatrix"], dict):
            obj = obj["imatrix"]
        elif "data" in obj and isinstance(obj["data"], dict):
            obj = obj["data"]
    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported JSON imatrix structure in {path}")
    out = {}
    for k, v in obj.items():
        if isinstance(v, dict):
            vals = v.get("values", v.get("sum2", v.get("data")))
            ncall = float(v.get("ncall", v.get("counts", 1.0)) or 1.0)
            if vals is not None:
                arr = np.asarray(vals, dtype=np.float32).reshape(-1)
                if ncall > 0.0:
                    arr = arr / ncall
                out[str(k)] = arr
        elif isinstance(v, (list, tuple)):
            out[str(k)] = np.asarray(v, dtype=np.float32).reshape(-1)
    return out


def _parse_imatrix_dat(path: str) -> dict:
    out = {}
    with open(path, "rb") as f:
        hdr = f.read(4)
        if len(hdr) < 4:
            raise ValueError(f"Truncated imatrix.dat: {path}")
        if hdr == b"GGUF":
            return _parse_imatrix_gguf(path)
        n_entries = struct.unpack("<i", hdr)[0]
        if n_entries <= 0 or n_entries > 100000:
            raise ValueError(f"Invalid imatrix.dat entry count {n_entries} in {path}")
        for _ in range(n_entries):
            raw_nlen = f.read(4)
            if len(raw_nlen) < 4:
                break
            nlen = struct.unpack("<i", raw_nlen)[0]
            if nlen <= 0 or nlen > 4096:
                raise ValueError(f"Invalid tensor name length {nlen} in {path}")
            name = f.read(nlen).decode("utf-8", errors="ignore")
            meta = f.read(8)
            if len(meta) < 8:
                raise ValueError(f"Truncated imatrix.dat entry '{name}' in {path}")
            ncall, nval = struct.unpack("<ii", meta)
            if nval < 0 or nval > 1048576:
                raise ValueError(f"Invalid imatrix.dat vector size {nval} for '{name}'")
            raw_vals = f.read(nval * 4)
            if len(raw_vals) != nval * 4:
                raise ValueError(f"Truncated imatrix.dat values for '{name}'")
            arr = np.frombuffer(raw_vals, dtype=np.float32).copy()
            if ncall > 0:
                arr /= float(ncall)
            out[name] = arr
    return out


def _parse_imatrix_txt(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if ":" in s:
                name, rest = s.split(":", 1)
                parts = rest.replace(",", " ").split()
            else:
                toks = s.split()
                if len(toks) < 2:
                    continue
                name, parts = toks[0], toks[1:]
            vals = [float(x) for x in parts]
            if vals:
                out[name.strip()] = np.asarray(vals, dtype=np.float32)
    return out


def load_imatrix(path: str) -> dict:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"imatrix file not found: {path}")
    low = path.lower()
    if low.endswith(".json"):
        return _parse_imatrix_json(path)
    if low.endswith(".npz"):
        npz = np.load(path)
        return {k: np.asarray(npz[k], dtype=np.float32).reshape(-1) for k in npz.files}
    if low.endswith(".txt"):
        return _parse_imatrix_txt(path)
    if low.endswith(".gguf"):
        return _parse_imatrix_gguf(path)
    with open(path, "rb") as f:
        head = f.read(16)
    if head.startswith(b"GGUF"):
        return _parse_imatrix_gguf(path)
    if head.lstrip().startswith(b"{"):
        return _parse_imatrix_json(path)
    return _parse_imatrix_dat(path)


def _imatrix_candidates(qmx_name: str) -> list:
    cands = [qmx_name]
    if not qmx_name.endswith(".weight"):
        cands.append(qmx_name + ".weight")
    if qmx_name == "token_emb.weight":
        cands.extend([
            "token_embd.weight",
            "model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "embed_tokens.weight",
        ])
    elif qmx_name == "lm_head.weight":
        cands.extend([
            "output.weight",
            "language_model.lm_head.weight",
        ])
    elif qmx_name.startswith("blk."):
        parts = qmx_name.split(".")
        if len(parts) == 3:
            lidx, role = parts[1], parts[2]
            gguf_role = {
                "attn_q": "attn_q",
                "attn_k": "attn_k",
                "attn_v": "attn_v",
                "attn_wo": "attn_output",
                "ffn_gate": "ffn_gate",
                "ffn_up": "ffn_up",
                "ffn_down": "ffn_down",
            }.get(role)
            if gguf_role:
                cands.append(f"blk.{lidx}.{gguf_role}.weight")
                cands.append(f"blk.{lidx}.{gguf_role}")
            hf_role = {
                "attn_q": "self_attn.q_proj.weight",
                "attn_k": "self_attn.k_proj.weight",
                "attn_v": "self_attn.v_proj.weight",
                "attn_wo": "self_attn.o_proj.weight",
                "ffn_gate": "mlp.gate_proj.weight",
                "ffn_up": "mlp.up_proj.weight",
                "ffn_down": "mlp.down_proj.weight",
            }.get(role)
            if hf_role:
                cands.append(f"model.layers.{lidx}.{hf_role}")
                cands.append(f"language_model.model.layers.{lidx}.{hf_role}")
                cands.append(f"layers.{lidx}.{hf_role}")
    return cands


def resolve_imatrix_vector(imatrix_map, qmx_name: str, expected_cols: int):
    if not imatrix_map:
        return None
    for key in _imatrix_candidates(qmx_name):
        vec = imatrix_map.get(key)
        if vec is not None and vec.ndim == 1 and vec.shape[0] == expected_cols:
            return vec
    return None


def quantize_matrix_tiled(mat: np.ndarray, quant_type: int, per_tensor_scale: bool = False, importance=None):
    assert mat.ndim == 2
    orig_rows, orig_cols = mat.shape
    pad_r = (TILE_ROWS - (orig_rows % TILE_ROWS)) % TILE_ROWS
    pad_c = (TILE_COLS - (orig_cols % TILE_COLS)) % TILE_COLS
    if pad_r > 0 or pad_c > 0:
        mat = np.pad(mat, ((0, pad_r), (0, pad_c)), mode="constant")

    rows, cols = mat.shape
    n_tr = rows // TILE_ROWS
    n_tc = cols // TILE_COLS

    tiles = mat.reshape(n_tr, TILE_ROWS, n_tc, TILE_COLS).transpose(0, 2, 1, 3).reshape(-1, 512)
    num_tiles = tiles.shape[0]

    imp_tc = None
    if importance is not None:
        imp_vec = np.asarray(importance, dtype=np.float32).reshape(-1)
        if imp_vec.shape[0] == orig_cols:
            imp_vec = np.where(np.isfinite(imp_vec) & (imp_vec > 0.0), imp_vec, 0.0)
            pos_mask = imp_vec > 0.0
            if np.any(pos_mask):
                imp_vec = imp_vec / float(np.mean(imp_vec[pos_mask]))
                imp_vec = np.maximum(imp_vec, 1e-4).astype(np.float32)
                if pad_c > 0:
                    imp_vec = np.pad(imp_vec, (0, pad_c), mode="constant", constant_values=0.0)
                imp_tc = imp_vec.reshape(n_tc, TILE_COLS)

    global_gamma = max(float(np.mean(np.abs(tiles))), 1e-6) if per_tensor_scale else 0.0

    scales_list = []
    data_list = []
    chunk_tiles = 4096

    for start in range(0, num_tiles, chunk_tiles):
        blk = tiles[start : start + chunk_tiles].astype(np.float32, copy=False)
        n_blk = blk.shape[0]
        imp_512 = None
        imp_r32 = None
        if imp_tc is not None:
            tc_idx = np.arange(start, start + n_blk, dtype=np.int64) % n_tc
            imp_rows = imp_tc[tc_idx]
            imp_512 = np.broadcast_to(imp_rows[:, None, :], (n_blk, TILE_ROWS, TILE_COLS)).reshape(n_blk, 512)
            imp_r32 = np.broadcast_to(imp_rows[:, None, :], (n_blk, TILE_ROWS, TILE_COLS)).reshape(-1, TILE_COLS)

        if quant_type == QMX_QUANT_BINARY_1BIT:
            if per_tensor_scale:
                sc = np.full((n_blk, 1), global_gamma, dtype=np.float32)
            elif imp_512 is not None:
                w_sum = np.sum(imp_512, axis=1, keepdims=True)
                sc = np.where(
                    w_sum > 0.0,
                    np.sum(imp_512 * np.abs(blk), axis=1, keepdims=True) / w_sum,
                    np.mean(np.abs(blk), axis=1, keepdims=True),
                )
                sc = np.maximum(sc, 1e-8).astype(np.float32)
            else:
                sc = np.maximum(np.mean(np.abs(blk), axis=1, keepdims=True), 1e-8).astype(np.float32)
            bits = (blk >= 0.0).astype(np.uint8).reshape(-1, 8)
            packed = np.zeros(bits.shape[0], dtype=np.uint8)
            for k in range(8):
                packed |= (bits[:, k] << k)
            scales_list.append(sc.reshape(-1).tobytes())
            data_list.append(packed.tobytes())

        elif quant_type == QMX_QUANT_TERNARY_158:
            if per_tensor_scale:
                sc = np.full((n_blk, 1), global_gamma, dtype=np.float32)
                best_q = np.clip(np.round(blk / sc), -1.0, 1.0).astype(np.int8)
            elif imp_512 is not None:
                abs_blk = np.abs(blk)
                max_abs = np.max(abs_blk, axis=1, keepdims=True)
                w_sum = np.sum(imp_512, axis=1, keepdims=True)
                best_score = np.full((n_blk, 1), -1.0, dtype=np.float32)
                best_sc = np.maximum(
                    np.where(w_sum > 0.0, np.sum(imp_512 * abs_blk, axis=1, keepdims=True) / w_sum, np.mean(abs_blk, axis=1, keepdims=True)),
                    1e-8,
                ).astype(np.float32)
                best_q = np.clip(np.round(blk / best_sc), -1.0, 1.0).astype(np.int8)

                for beta in np.linspace(0.10, 0.65, 16, dtype=np.float32):
                    thr = max_abs * beta
                    mask = abs_blk > thr
                    qq = np.sum(imp_512 * mask, axis=1, keepdims=True)
                    wq = np.sum(imp_512 * abs_blk * mask, axis=1, keepdims=True)
                    sc_cand = np.where(qq > 0.0, wq / qq, 0.0)
                    score = wq * sc_cand
                    improve = score > best_score
                    if np.any(improve):
                        best_score = np.where(improve, score, best_score)
                        best_sc = np.where(improve, sc_cand, best_sc)
                        q_cand = np.where(blk > thr, 1, np.where(blk < -thr, -1, 0)).astype(np.int8)
                        best_q = np.where(improve, q_cand, best_q)

                sc = np.maximum(best_sc, 1e-8).astype(np.float32)
            else:
                abs_blk = np.abs(blk)
                max_abs = np.max(abs_blk, axis=1, keepdims=True)
                best_score = np.full((n_blk, 1), -1.0, dtype=np.float32)
                best_sc = np.maximum(np.mean(abs_blk, axis=1, keepdims=True), 1e-8).astype(np.float32)
                best_q = np.clip(np.round(blk / best_sc), -1.0, 1.0).astype(np.int8)

                for beta in np.linspace(0.14, 0.62, 13, dtype=np.float32):
                    thr = max_abs * beta
                    mask = abs_blk > thr
                    nnz = np.sum(mask, axis=1, keepdims=True).astype(np.float32)
                    wq = np.sum(abs_blk * mask, axis=1, keepdims=True)
                    sc_cand = np.where(nnz > 0.0, wq / nnz, 0.0)
                    score = wq * sc_cand
                    improve = score > best_score
                    if np.any(improve):
                        best_score = np.where(improve, score, best_score)
                        best_sc = np.where(improve, sc_cand, best_sc)
                        q_cand = np.where(blk > thr, 1, np.where(blk < -thr, -1, 0)).astype(np.int8)
                        best_q = np.where(improve, q_cand, best_q)

                sc = np.maximum(best_sc, 1e-8).astype(np.float32)

            codes = np.zeros_like(best_q, dtype=np.uint8)
            codes[best_q == 1] = 1
            codes[best_q == -1] = 2
            codes = codes.reshape(-1, 4)
            packed = (
                codes[:, 0]
                | (codes[:, 1] << 2)
                | (codes[:, 2] << 4)
                | (codes[:, 3] << 6)
            ).astype(np.uint8)
            scales_list.append(sc.reshape(-1).tobytes())
            data_list.append(packed.tobytes())

        elif quant_type == QMX_QUANT_Q4_SYM:
            with np.errstate(divide="ignore", invalid="ignore"):
                max_abs = np.max(np.abs(blk), axis=1, keepdims=True)
                best_score = np.full((n_blk, 1), -1.0, dtype=np.float32)
                best_sc = (max_abs / 7.0).astype(np.float32)
                inv_init = np.where(best_sc == 0.0, 0.0, 1.0 / best_sc)
                best_q = np.clip(np.round(blk * inv_init), -8.0, 7.0).astype(np.int8)

                if imp_512 is not None:
                    w_blk = imp_512 * blk
                    alphas = np.linspace(0.55, 1.00, 19, dtype=np.float32)
                    for alpha in alphas:
                        sc_try = (max_abs * alpha) / 7.5
                        inv_try = np.where(sc_try == 0.0, 0.0, 1.0 / sc_try)
                        q_try = np.clip(np.round(blk * inv_try), -8.0, 7.0)
                        wq = np.sum(w_blk * q_try, axis=1, keepdims=True)
                        qq = np.sum(imp_512 * q_try * q_try, axis=1, keepdims=True)
                        sc_opt = np.where(qq > 0.0, wq / qq, 0.0)
                        score = wq * sc_opt
                        improve = (score > best_score) & (sc_opt >= 0.0)
                        if np.any(improve):
                            best_score = np.where(improve, score, best_score)
                            best_sc = np.where(improve, sc_opt, best_sc)
                            best_q = np.where(improve, q_try.astype(np.int8), best_q)
                    inv_ref = np.where(best_sc > 0.0, 1.0 / best_sc, 0.0)
                    q_ref = np.clip(np.round(blk * inv_ref), -8.0, 7.0)
                    wq_ref = np.sum(w_blk * q_ref, axis=1, keepdims=True)
                    qq_ref = np.sum(imp_512 * q_ref * q_ref, axis=1, keepdims=True)
                    sc_ref = np.where(qq_ref > 0.0, wq_ref / qq_ref, 0.0)
                    score_ref = wq_ref * sc_ref
                    imp_ref = (score_ref > best_score) & (sc_ref >= 0.0)
                    if np.any(imp_ref):
                        best_sc = np.where(imp_ref, sc_ref, best_sc)
                        best_q = np.where(imp_ref, q_ref.astype(np.int8), best_q)
                else:
                    for alpha in np.linspace(0.68, 1.00, 13, dtype=np.float32):
                        sc_try = (max_abs * alpha) / 7.5
                        inv_try = np.where(sc_try == 0.0, 0.0, 1.0 / sc_try)
                        q_try = np.clip(np.round(blk * inv_try), -8.0, 7.0)
                        wq = np.sum(blk * q_try, axis=1, keepdims=True)
                        qq = np.sum(q_try * q_try, axis=1, keepdims=True)
                        sc_opt = np.where(qq > 0.0, wq / qq, 0.0)
                        score = wq * sc_opt
                        improve = score > best_score
                        if np.any(improve):
                            best_score = np.where(improve, score, best_score)
                            best_sc = np.where(improve, sc_opt, best_sc)
                            best_q = np.where(improve, q_try.astype(np.int8), best_q)

            u = (best_q + 8).astype(np.uint8).reshape(-1, 2)
            packed = (u[:, 0] | (u[:, 1] << 4)).astype(np.uint8)
            scales_list.append(best_sc.astype(np.float32).reshape(-1).tobytes())
            data_list.append(packed.tobytes())

        elif quant_type == QMX_QUANT_Q4_ROW32:
            with np.errstate(divide="ignore", invalid="ignore"):
                rows32 = blk.reshape(-1, TILE_COLS)
                max_abs = np.max(np.abs(rows32), axis=1, keepdims=True)
                best_score = np.full((rows32.shape[0], 1), -1.0, dtype=np.float32)
                best_sc = (max_abs / 7.0).astype(np.float32)
                inv_init = np.where(best_sc == 0.0, 0.0, 1.0 / best_sc)
                best_q = np.clip(np.round(rows32 * inv_init), -8.0, 7.0).astype(np.int8)

                if imp_r32 is not None:
                    w_rows = imp_r32 * rows32
                    for alpha in np.linspace(0.55, 1.00, 15, dtype=np.float32):
                        sc_try = (max_abs * alpha) / 7.5
                        inv_try = np.where(sc_try == 0.0, 0.0, 1.0 / sc_try)
                        q_try = np.clip(np.round(rows32 * inv_try), -8.0, 7.0)
                        wq = np.sum(w_rows * q_try, axis=1, keepdims=True)
                        qq = np.sum(imp_r32 * q_try * q_try, axis=1, keepdims=True)
                        sc_opt = np.where(qq > 0.0, wq / qq, 0.0)
                        score = wq * sc_opt
                        improve = (score > best_score) & (sc_opt >= 0.0)
                        if np.any(improve):
                            best_score = np.where(improve, score, best_score)
                            best_sc = np.where(improve, sc_opt, best_sc)
                            best_q = np.where(improve, q_try.astype(np.int8), best_q)
                    inv_ref = np.where(best_sc > 0.0, 1.0 / best_sc, 0.0)
                    q_ref = np.clip(np.round(rows32 * inv_ref), -8.0, 7.0)
                    wq_ref = np.sum(w_rows * q_ref, axis=1, keepdims=True)
                    qq_ref = np.sum(imp_r32 * q_ref * q_ref, axis=1, keepdims=True)
                    sc_ref = np.where(qq_ref > 0.0, wq_ref / qq_ref, 0.0)
                    score_ref = wq_ref * sc_ref
                    imp_ref = (score_ref > best_score) & (sc_ref >= 0.0)
                    if np.any(imp_ref):
                        best_sc = np.where(imp_ref, sc_ref, best_sc)
                        best_q = np.where(imp_ref, q_ref.astype(np.int8), best_q)
                else:
                    for alpha in np.linspace(0.72, 1.00, 9, dtype=np.float32):
                        sc_try = (max_abs * alpha) / 7.5
                        inv_try = np.where(sc_try == 0.0, 0.0, 1.0 / sc_try)
                        q_try = np.clip(np.round(rows32 * inv_try), -8.0, 7.0)
                        wq = np.sum(rows32 * q_try, axis=1, keepdims=True)
                        qq = np.sum(q_try * q_try, axis=1, keepdims=True)
                        sc_opt = np.where(qq > 0.0, wq / qq, 0.0)
                        score = wq * sc_opt
                        improve = score > best_score
                        if np.any(improve):
                            best_score = np.where(improve, score, best_score)
                            best_sc = np.where(improve, sc_opt, best_sc)
                            best_q = np.where(improve, q_try.astype(np.int8), best_q)

            u = (best_q + 8).astype(np.uint8).reshape(-1, 2)
            packed = (u[:, 0] | (u[:, 1] << 4)).astype(np.uint8)
            scales_list.append(best_sc.astype(np.float16).reshape(-1).tobytes())
            data_list.append(packed.tobytes())

        elif quant_type == QMX_QUANT_Q8_SYM:
            with np.errstate(divide="ignore", invalid="ignore"):
                max_abs = np.max(np.abs(blk), axis=1, keepdims=True)
                sc = (max_abs / 127.0).astype(np.float32)
                inv_sc = np.where(sc == 0.0, 0.0, 1.0 / sc)
                q_f = np.clip(np.round(blk * inv_sc), -127.0, 127.0)
                if imp_512 is not None:
                    wq = np.sum(imp_512 * blk * q_f, axis=1, keepdims=True)
                    qq = np.sum(imp_512 * q_f * q_f, axis=1, keepdims=True)
                else:
                    wq = np.sum(blk * q_f, axis=1, keepdims=True)
                    qq = np.sum(q_f * q_f, axis=1, keepdims=True)
                sc_opt = np.where(qq > 0.0, wq / qq, sc).astype(np.float32)
            q = q_f.astype(np.int8)
            scales_list.append(sc_opt.reshape(-1).tobytes())
            data_list.append(q.tobytes())

        elif quant_type == QMX_QUANT_Q8_ROW32:
            with np.errstate(divide="ignore", invalid="ignore"):
                rows32 = blk.reshape(-1, TILE_COLS)
                max_abs = np.max(np.abs(rows32), axis=1, keepdims=True)
                sc = (max_abs / 127.0).astype(np.float32)
                inv_sc = np.where(sc == 0.0, 0.0, 1.0 / sc)
                q_f = np.clip(np.round(rows32 * inv_sc), -127.0, 127.0)
                if imp_r32 is not None:
                    wq = np.sum(imp_r32 * rows32 * q_f, axis=1, keepdims=True)
                    qq = np.sum(imp_r32 * q_f * q_f, axis=1, keepdims=True)
                else:
                    wq = np.sum(rows32 * q_f, axis=1, keepdims=True)
                    qq = np.sum(q_f * q_f, axis=1, keepdims=True)
                sc_opt = np.where(qq > 0.0, wq / qq, sc).astype(np.float16)
            q = q_f.astype(np.int8)
            scales_list.append(sc_opt.reshape(-1).tobytes())
            data_list.append(q.tobytes())

        else:
            raise ValueError(f"Unsupported tiled quant_type: {quant_type}")

    return b"".join(scales_list), b"".join(data_list), rows, cols

def build_layer_recipe(config: dict):
    """
    Compiles the 8-byte Layer Recipe VM instruction stream for a transformer layer.
    """
    has_qkv_bias = bool(config.get("has_qkv_bias", False))
    has_o_bias = bool(config.get("has_o_bias", False))
    has_subnorm = bool(config.get("has_subnorm", False))
    has_qk_norm = bool(config.get("has_qk_norm", False))
    has_post_norm = bool(config.get("has_post_norm", False))
    use_layernorm = bool(config.get("use_layernorm", False))
    has_norm_bias = bool(config.get("has_norm_bias", False))
    act_type = config.get("activation", "swiglu")
    rope_flags = 1 if config.get("rope_split_half", False) else 0
    norm_op = QMX_OP_LAYERNORM if use_layernorm else QMX_OP_RMSNORM

    ops = []
    # 1. Attention Norm + Q/(K/V) Projections
    kv_shared_reader = bool(config.get("kv_shared_reader", False))
    has_v_norm = bool(config.get("has_v_norm", False))
    k_eq_v = bool(config.get("k_eq_v", False))
    attn_flags = QMX_ATTN_FLAG_SCALE_1 if bool(config.get("attn_scale_1", False)) else 0
    ops.append((norm_op, 0, TID_ATTN_NORM, BUF_X, BUF_XB))
    if has_norm_bias:
        ops.append((QMX_OP_ADD_BIAS, 0, TID_ATTN_NORM_BIAS, BUF_XB, BUF_XB))
    ops.append((QMX_OP_QUANT_ACT, 0, TID_NONE, BUF_XB, BUF_XB))
    ops.append((QMX_OP_MATMUL, 0, TID_ATTN_Q, BUF_XB, BUF_Q))
    if has_qkv_bias:
        ops.append((QMX_OP_ADD_BIAS, 0, TID_ATTN_Q_BIAS, BUF_Q, BUF_Q))
    if has_qk_norm:
        ops.append((QMX_OP_QK_NORM, 0, TID_ATTN_Q_NORM, BUF_Q, BUF_Q))
    if not kv_shared_reader:
        ops.append((QMX_OP_MATMUL, 0, TID_ATTN_K, BUF_XB, BUF_K))
        if has_qkv_bias:
            ops.append((QMX_OP_ADD_BIAS, 0, TID_ATTN_K_BIAS, BUF_K, BUF_K))
        if k_eq_v:
            if has_v_norm:
                ops.append((QMX_OP_QK_NORM, 0, TID_NONE, BUF_K, BUF_V))
            if has_qk_norm:
                ops.append((QMX_OP_QK_NORM, 0, TID_ATTN_K_NORM, BUF_K, BUF_K))
        else:
            if has_qk_norm:
                ops.append((QMX_OP_QK_NORM, 0, TID_ATTN_K_NORM, BUF_K, BUF_K))
            ops.append((QMX_OP_MATMUL, 0, TID_ATTN_V, BUF_XB, BUF_V))
            if has_qkv_bias:
                ops.append((QMX_OP_ADD_BIAS, 0, TID_ATTN_V_BIAS, BUF_V, BUF_V))
            if has_v_norm:
                ops.append((QMX_OP_QK_NORM, 0, TID_NONE, BUF_V, BUF_V))

    # 2. RoPE + Causal GQA Attention
    if kv_shared_reader:
        ops.append((QMX_OP_ROPE, rope_flags | QMX_ROPE_FLAG_Q_ONLY, TID_NONE, BUF_Q, BUF_Q))
    else:
        ops.append((QMX_OP_ROPE, rope_flags, TID_NONE, BUF_Q, BUF_K))
    ops.append((QMX_OP_ATTN, attn_flags, TID_NONE, BUF_Q, BUF_XB))

    # 3. Optional BitNet SubNorm before Wo + Output Projection + Optional Post-Attn Norm + Residual
    if has_subnorm:
        sub_tid = TID_ATTN_SUBNORM if config.get("has_subnorm_weights", False) else TID_NONE
        ops.append((QMX_OP_SUBNORM, 0, sub_tid, BUF_XB, BUF_XB))
    ops.append((QMX_OP_QUANT_ACT, 0, TID_NONE, BUF_XB, BUF_XB))
    ops.append((QMX_OP_MATMUL, 0, TID_ATTN_WO, BUF_XB, BUF_XB2))
    if has_o_bias:
        ops.append((QMX_OP_ADD_BIAS, 0, TID_ATTN_O_BIAS, BUF_XB2, BUF_XB2))
    if has_post_norm:
        ops.append((norm_op, 0, TID_ATTN_POST_NORM, BUF_XB2, BUF_XB2))
    ops.append((QMX_OP_RESIDUAL_ADD, 0, TID_NONE, BUF_XB2, BUF_X))

    # 4. FFN Norm + Sparse MoE or Dense Gate/Up/Down
    ops.append((norm_op, 0, TID_FFN_NORM, BUF_X, BUF_XB))
    if has_norm_bias:
        ops.append((QMX_OP_ADD_BIAS, 0, TID_FFN_NORM_BIAS, BUF_XB, BUF_XB))
    if config.get("is_moe", False):
        ops.append((QMX_OP_MOE_FFN, 0, TID_NONE, BUF_XB, BUF_XB2))
    else:
        ops.append((QMX_OP_QUANT_ACT, 0, TID_NONE, BUF_XB, BUF_XB))
        ops.append((QMX_OP_MATMUL, 0, TID_FFN_GATE, BUF_XB, BUF_HB_GATE))
        ops.append((QMX_OP_MATMUL, 0, TID_FFN_UP, BUF_XB, BUF_HB_UP))

        if act_type == "relu2":
            ops.append((QMX_OP_RELU2, 0, TID_NONE, BUF_HB_GATE, BUF_HB_UP))
        elif act_type == "geglu":
            ops.append((QMX_OP_GEGLU, 0, TID_NONE, BUF_HB_GATE, BUF_HB_UP))
        else:
            ops.append((QMX_OP_SWIGLU, 0, TID_NONE, BUF_HB_GATE, BUF_HB_UP))

        # 5. Optional BitNet SubNorm before W2 + Down Projection
        if has_subnorm:
            sub_tid = TID_FFN_SUBNORM if config.get("has_subnorm_weights", False) else TID_NONE
            ops.append((QMX_OP_SUBNORM, 0, sub_tid, BUF_HB_UP, BUF_HB_UP))
        ops.append((QMX_OP_QUANT_ACT, 0, TID_NONE, BUF_HB_UP, BUF_HB_UP))
        ops.append((QMX_OP_MATMUL, 0, TID_FFN_DOWN, BUF_HB_UP, BUF_XB2))
    if has_post_norm:
        ops.append((norm_op, 0, TID_FFN_POST_NORM, BUF_XB2, BUF_XB2))
    ops.append((QMX_OP_RESIDUAL_ADD, 0, TID_NONE, BUF_XB2, BUF_X))
    if config.get("has_ple", False):
        ops.append((QMX_OP_PLE_MIX, 0, TID_NONE, BUF_X, BUF_X))
    if config.get("has_layer_scale", False):
        ops.append((QMX_OP_SCALE_MUL, 0, TID_LAYER_SCALE, BUF_X, BUF_X))

    recipe_bytes = bytearray()
    for op, flg, tid, src, dst in ops:
        recipe_bytes.extend(struct.pack("<BBHHH", op, flg, tid, src, dst))
    return bytes(recipe_bytes), len(ops)


def _gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def serialize_qmx_tokenizer(vocab_pieces: list, merges_tuples: list, bos_id: int, eos_id: int, eot_id: int, is_byte_level: bool, split_digits: bool = False) -> bytes:
    vocab_size = len(vocab_pieces)
    offsets = bytearray()
    pool = bytearray()
    max_len = 1

    for p in vocab_pieces:
        if len(p) > max_len:
            max_len = len(p)
        offsets.extend(struct.pack("<I", len(pool)))
        pool.extend(p)
        pool.append(0)
    while (len(pool) % 4) != 0:
        pool.append(0)

    merges_sorted = sorted(merges_tuples, key=lambda m: (m[0] << 32) | m[1])
    merges_buf = bytearray()
    for left_id, right_id, target_id, rank in merges_sorted:
        merges_buf.extend(struct.pack("<IIII", left_id, right_id, target_id, rank))

    flags = (1 if is_byte_level else 0) | (2 if split_digits else 0)
    hdr = struct.pack(
        "<IIIIiiiI",
        QMX_TOKENIZER_MAGIC,
        vocab_size,
        len(merges_sorted),
        max_len,
        bos_id,
        eos_id,
        eot_id,
        flags,
    )
    assert len(hdr) == 32

    out = bytearray(hdr)
    out.extend(offsets)
    out.extend(struct.pack("<I", len(pool)))
    out.extend(pool)
    out.extend(merges_buf)
    return bytes(out)


class _CallbackGuard:
    def __init__(self, fn):
        self._fn = fn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if callable(self._fn):
            self._fn()
        return False


class NativeSafeTensors:
    def __init__(self, path: str):
        self.fp = open(path, "rb")
        try:
            hdr_len = struct.unpack("<Q", self.fp.read(8))[0]
            self.header = json.loads(self.fp.read(hdr_len).decode("utf-8"))
            self.data_base = 8 + hdr_len
        except Exception:
            self.close()
            raise

    def close(self):
        fp = getattr(self, "fp", None)
        if fp is not None and not fp.closed:
            fp.close()
        self.fp = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        self.close()

    def keys(self):
        return [k for k in self.header.keys() if k != "__metadata__"]

    def get_tensor(self, name: str) -> np.ndarray:
        if self.fp is None or self.fp.closed:
            raise ValueError("SafeTensors file handle is closed")
        meta = self.header[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        self.fp.seek(self.data_base + start)
        raw = self.fp.read(end - start)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "BF16":
            u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")


def build_tokenizer_from_hf_json(tok_json_path: str, vocab_size: int, cfg_bos=None, cfg_eos=None) -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model_obj = data.get("model", {})
    vocab_raw = model_obj.get("vocab", {})
    pre_str = json.dumps(data.get("pre_tokenizer", {}))
    dec_str = json.dumps(data.get("decoder", {})) + pre_str
    is_byte_level = ("ByteLevel" in dec_str) or (len(vocab_raw) >= 49000)
    has_individual_digits = ('"individual_digits": true' in pre_str)
    has_single_pn = (r"\\p{N}" in pre_str) and (r"\\p{N}{1,3}" not in pre_str) and (r"\\p{N}{1,2}" not in pre_str)
    split_digits = is_byte_level and (has_individual_digits or has_single_pn)
    u2b = _gpt2_bytes_to_unicode() if is_byte_level else None

    def piece_to_bytes(piece_str: str) -> bytes:
        if piece_str.startswith("<0x") and piece_str.endswith(">") and len(piece_str) == 6:
            try:
                return bytes([int(piece_str[3:5], 16)])
            except ValueError:
                return piece_str.encode("utf-8")
        if is_byte_level and u2b is not None:
            out_b = bytearray()
            for ch in piece_str:
                if ch in u2b:
                    out_b.append(u2b[ch])
                else:
                    out_b.extend(ch.encode("utf-8"))
            return bytes(out_b)
        return piece_str.replace("\u2581", " ").replace("\u0120", " ").encode("utf-8")

    id_to_raw = {}
    str_to_id = {}
    if isinstance(vocab_raw, list):
        for idx, item in enumerate(vocab_raw):
            if isinstance(item, (list, tuple)) and len(item) >= 1:
                s = str(item[0])
                id_to_raw[idx] = s
                str_to_id[s] = idx
    elif isinstance(vocab_raw, dict):
        for piece_str, idx in vocab_raw.items():
            i = int(idx)
            s = str(piece_str)
            id_to_raw[i] = s
            str_to_id[s] = i

    bos_id = int(cfg_bos) if isinstance(cfg_bos, int) else -1
    eos_id = -1
    eot_id = -1
    if isinstance(cfg_eos, int):
        eos_id = int(cfg_eos)
    elif isinstance(cfg_eos, list) and len(cfg_eos) > 0:
        eos_id = int(cfg_eos[0])
        if len(cfg_eos) > 1:
            eot_id = int(cfg_eos[1])

    special_contents = set()
    for added in data.get("added_tokens", []):
        aid = int(added.get("id", -1))
        content = str(added.get("content", ""))
        if 0 <= aid < vocab_size:
            id_to_raw[aid] = content
            str_to_id[content] = aid
            if content and (added.get("special", False) or not added.get("normalized", False)):
                special_contents.add(content)
        if bos_id < 0 and content in ("<s>", "<|begin_of_text|>", "<bos>", "<\uff5cbegin\u2581of\u2581sentence\uff5c>"):
            bos_id = aid
        elif content in ("</s>", "<|end_of_text|>", "<|endoftext|>", "<eos>", "<\uff5cend\u2581of\u2581sentence\uff5c>"):
            if eos_id < 0:
                eos_id = aid
        elif content in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|end|>"):
            eot_id = aid
    if eos_id < 0:
        eos_id = eot_id if eot_id >= 0 else 2

    vocab_pieces = []
    for i in range(vocab_size):
        raw_s = id_to_raw.get(i, "")
        if raw_s == "":
            vocab_pieces.append(b"")
        elif raw_s in special_contents or (raw_s.startswith("<|") and raw_s.endswith("|>")) or raw_s in (
            "<s>", "</s>", "<unk>", "<pad>", "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>", "<think>", "</think>"
        ):
            vocab_pieces.append(raw_s.encode("utf-8"))
        else:
            vocab_pieces.append(piece_to_bytes(raw_s))

    merges_tuples = []
    seen_pairs = set()
    for rank, m in enumerate(model_obj.get("merges", [])):
        if isinstance(m, str):
            parts = m.split(" ", 1)
            if len(parts) != 2:
                continue
            p1, p2 = parts[0], parts[1]
        elif isinstance(m, (list, tuple)) and len(m) >= 2:
            p1, p2 = str(m[0]), str(m[1])
        else:
            continue

        id1 = str_to_id.get(p1)
        id2 = str_to_id.get(p2)
        idt = str_to_id.get(p1 + p2)
        if id1 is not None and id2 is not None and idt is not None:
            pair_key = (id1 << 32) | id2
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                merges_tuples.append((id1, id2, idt, rank))

    return serialize_qmx_tokenizer(vocab_pieces, merges_tuples, bos_id, eos_id, eot_id, is_byte_level, split_digits=split_digits)


def build_tokenizer_from_karpathy_bin(bin_path: str, vocab_size: int) -> bytes:
    with open(bin_path, "rb") as f:
        _max_len = struct.unpack("<I", f.read(4))[0]
        raw_items = []
        for _ in range(vocab_size):
            hdr = f.read(8)
            if len(hdr) < 8:
                raw_items.append((b"", -1e10))
                continue
            score, slen = struct.unpack("<fI", hdr)
            sbytes = f.read(slen)
            raw_items.append((sbytes, score))

    vocab_pieces = []
    bytes_to_id = {}
    for i, (sbytes, _) in enumerate(raw_items):
        if len(sbytes) == 6 and sbytes.startswith(b"<0x") and sbytes.endswith(b">"):
            try:
                b_val = bytes([int(sbytes[3:5], 16)])
                vocab_pieces.append(b_val)
                if b_val not in bytes_to_id:
                    bytes_to_id[b_val] = i
                continue
            except ValueError:
                pass
        vocab_pieces.append(sbytes)
        if sbytes and sbytes not in bytes_to_id:
            bytes_to_id[sbytes] = i

    merges_candidates = []
    for target_id, ((raw_s, score), p_bytes) in enumerate(zip(raw_items, vocab_pieces)):
        if len(p_bytes) < 2 or raw_s.startswith(b"<0x"):
            continue
        for split in range(1, len(p_bytes)):
            left_b = p_bytes[:split]
            right_b = p_bytes[split:]
            lid = bytes_to_id.get(left_b)
            rid = bytes_to_id.get(right_b)
            if lid is not None and rid is not None:
                merges_candidates.append((-score, lid, rid, target_id))

    merges_candidates.sort(key=lambda x: x[0])
    merges_tuples = []
    seen_pairs = set()
    for rank, (_, lid, rid, tid) in enumerate(merges_candidates):
        pk = (lid << 32) | rid
        if pk not in seen_pairs:
            seen_pairs.add(pk)
            merges_tuples.append((lid, rid, tid, rank))

    return serialize_qmx_tokenizer(vocab_pieces, merges_tuples, 1, 2, -1, False)


def _build_gemma4_layout_and_recipes(config_base: dict, layer_specs: list):
    """Build deduplicated RECIPE_TABLE + LAYER_DESC for Gemma 4 (E2B/E4B/12B/31B)."""
    recipes = []
    rec_map = {}
    layer_descs = []
    for ls in layer_specs:
        rkey = (
            bool(ls["kv_shared"]),
            bool(ls["k_eq_v"]),
            bool(ls["has_ple"]),
            bool(ls["has_layer_scale"]),
            bool(ls.get("is_moe", False)),
        )
        if rkey not in rec_map:
            rcfg = dict(config_base)
            rcfg["kv_shared_reader"] = rkey[0]
            rcfg["k_eq_v"]           = rkey[1]
            rcfg["has_ple"]          = rkey[2]
            rcfg["has_layer_scale"]  = rkey[3]
            rcfg["is_moe"]           = rkey[4]
            rcfg["has_v_norm"]       = True
            rcfg["attn_scale_1"]     = True
            rec_map[rkey] = len(recipes)
            recipes.append(build_layer_recipe(rcfg))
        layer_descs.append({
            "recipe_id": rec_map[rkey],
            "rope_profile_id": int(ls["rope_profile_id"]),
            "kv_src_layer": int(ls["kv_src_layer"]),
            "head_dim": int(ls["head_dim"]),
            "num_kv_heads": int(ls["num_kv_heads"]),
            "swa_window": int(ls["swa_window"]),
            "layer_flags": 0,
        })
    return recipes, layer_descs


def _load_gemma4_hf(model_dir, cfg, text_cfg, handles, key_to_handle, prefix, max_seq_override):
    def has_t(k): return k in key_to_handle
    def get_t(k):
        h = key_to_handle.get(k)
        return None if h is None else h.get_tensor(k).astype(np.float32)

    dim = int(text_cfg["hidden_size"])
    base_inter = int(text_cfg["intermediate_size"])
    n_layers = int(text_cfg["num_hidden_layers"])
    n_heads = int(text_cfg["num_attention_heads"])
    n_kv_local = int(text_cfg.get("num_key_value_heads", n_heads))
    n_kv_global = int(text_cfg.get("num_global_key_value_heads") or n_kv_local)
    hd_local = int(text_cfg.get("head_dim", dim // n_heads))
    hd_global = int(text_cfg.get("global_head_dim") or hd_local)
    rms_eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    vocab_size = int(text_cfg["vocab_size"])
    native_seq = int(text_cfg.get("max_position_embeddings", 131072))
    seq_len = max_seq_override if max_seq_override > 0 else min(native_seq, 4096)
    swa_win = int(text_cfg.get("sliding_window") or 512)
    logit_cap = float(text_cfg.get("final_logit_softcapping") or 30.0)

    layer_types = list(text_cfg.get("layer_types") or [])
    if len(layer_types) != n_layers:
        pat = int(text_cfg.get("sliding_window_pattern") or 5)
        layer_types = ["full_attention" if ((i + 1) % pat == 0) else "sliding_attention" for i in range(n_layers)]

    rp_cfg = text_cfg.get("rope_parameters") or {}
    rp_s = rp_cfg.get("sliding_attention") or {}
    rp_f = rp_cfg.get("full_attention") or {}
    theta_local = float(rp_s.get("rope_theta") or text_cfg.get("rope_local_base_freq") or 10000.0)
    theta_global = float(rp_f.get("rope_theta") or text_cfg.get("rope_theta") or 1000000.0)
    prf_global = float(rp_f.get("partial_rotary_factor") or text_cfg.get("partial_rotary_factor") or 0.25)
    rot_global = (int(hd_global * prf_global) & ~1) or hd_global
    global_rope_flags = QMX_ROPE_PROF_SPLIT_HALF | (QMX_ROPE_PROF_PROPORTIONAL if rot_global < hd_global else 0)
    rope_profiles = [
        {"theta": theta_local,  "scale_factor": 1.0, "rotary_dim": hd_local,   "freq_dim": hd_local,  "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_SPLIT_HALF},
        {"theta": theta_global, "scale_factor": 1.0, "rotary_dim": rot_global, "freq_dim": hd_global, "scale_type": QMX_ROPE_SCALE_NONE, "flags": global_rope_flags},
    ]

    num_shared = int(text_cfg.get("num_kv_shared_layers") or 0)
    first_shared = max(0, n_layers - num_shared)
    last_donor = {"sliding_attention": 0xFFFF, "full_attention": 0xFFFF}
    for i in range(first_shared):
        last_donor[layer_types[i]] = i

    ple_dim = int(text_cfg.get("hidden_size_per_layer_input") or 0)
    has_ple = (ple_dim > 0) and has_t(f"{prefix}embed_tokens_per_layer.weight")
    ple_vocab = int(text_cfg.get("vocab_size_per_layer_input") or vocab_size) if has_ple else 0
    double_wide = bool(text_cfg.get("use_double_wide_mlp", False))
    k_eq_v_cfg = bool(text_cfg.get("attention_k_eq_v", False))
    inter_max = base_inter * 2 if (double_wide and num_shared > 0) else base_inter

    shared_cls = bool(text_cfg.get("tie_word_embeddings", True)) or (not has_t(f"{prefix}lm_head.weight") and not has_t("lm_head.weight"))
    lm_head_k = f"{prefix}lm_head.weight" if has_t(f"{prefix}lm_head.weight") else "lm_head.weight"
    tok_bytes = build_tokenizer_from_hf(model_dir, vocab_size)

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{prefix}embed_tokens.weight": get_t(k)),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL,     lambda k=f"{prefix}norm.weight": get_t(k)),
    ]
    if not shared_cls:
        specs.append(("lm_head.weight", TID_LM_HEAD, 0xFFFF, True, QMX_PIN_STREAM_ONLY, lambda k=lm_head_k: get_t(k)))
    if has_ple:
        specs.extend([
            ("ple_emb.weight",       TID_PLE_EMB,       0xFFFF, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{prefix}embed_tokens_per_layer.weight": get_t(k)),
            ("ple_proj.weight",      TID_PLE_PROJ,      0xFFFF, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{prefix}per_layer_model_projection.weight": get_t(k)),
            ("ple_proj_norm.weight", TID_PLE_PROJ_NORM, 0xFFFF, False, QMX_PIN_CRITICAL,     lambda k=f"{prefix}per_layer_projection_norm.weight": get_t(k)),
        ])

    layer_specs = []
    for l in range(n_layers):
        lp = f"{prefix}layers.{l}."
        is_full = (layer_types[l] == "full_attention")
        is_sh = (l >= first_shared) or (not has_t(f"{lp}self_attn.k_proj.weight"))
        kv_src = last_donor[layer_types[l]] if is_sh else 0xFFFF
        is_kev = (not is_sh) and ((k_eq_v_cfg and is_full) or (not has_t(f"{lp}self_attn.v_proj.weight")))
        has_ls = has_t(f"{lp}layer_scalar")
        l_hd = hd_global if is_full else hd_local
        l_nkv = n_kv_global if is_full else n_kv_local

        specs.extend([
            (f"blk.{l}.attn_norm",      TID_ATTN_NORM,      l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}input_layernorm.weight": get_t(k)),
            (f"blk.{l}.attn_q",         TID_ATTN_Q,         l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.q_proj.weight": get_t(k)),
            (f"blk.{l}.attn_q_norm",    TID_ATTN_Q_NORM,    l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}self_attn.q_norm.weight": get_t(k)),
        ])
        if not is_sh:
            specs.extend([
                (f"blk.{l}.attn_k",      TID_ATTN_K,      l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.k_proj.weight": get_t(k)),
                (f"blk.{l}.attn_k_norm", TID_ATTN_K_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}self_attn.k_norm.weight": get_t(k)),
            ])
            if not is_kev:
                specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.v_proj.weight": get_t(k)))
        specs.extend([
            (f"blk.{l}.attn_wo",        TID_ATTN_WO,        l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.o_proj.weight": get_t(k)),
            (f"blk.{l}.attn_post_norm", TID_ATTN_POST_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}post_attention_layernorm.weight": get_t(k)),
            (f"blk.{l}.ffn_norm",       TID_FFN_NORM,       l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}pre_feedforward_layernorm.weight": get_t(k)),
            (f"blk.{l}.ffn_gate",       TID_FFN_GATE,       l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{lp}mlp.gate_proj.weight": get_t(k)),
            (f"blk.{l}.ffn_up",         TID_FFN_UP,         l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{lp}mlp.up_proj.weight": get_t(k)),
            (f"blk.{l}.ffn_down",       TID_FFN_DOWN,       l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{lp}mlp.down_proj.weight": get_t(k)),
            (f"blk.{l}.ffn_post_norm",  TID_FFN_POST_NORM,  l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}post_feedforward_layernorm.weight": get_t(k)),
        ])
        if has_ple:
            specs.extend([
                (f"blk.{l}.ple_inp_gate",  TID_PLE_INP_GATE,  l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{lp}per_layer_input_gate.weight": get_t(k)),
                (f"blk.{l}.ple_proj_out",  TID_PLE_PROJ_OUT,  l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{lp}per_layer_projection.weight": get_t(k)),
                (f"blk.{l}.ple_post_norm", TID_PLE_POST_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{lp}post_per_layer_input_norm.weight": get_t(k)),
            ])
        if has_ls:
            specs.append((f"blk.{l}.layer_scale", TID_LAYER_SCALE, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}layer_scalar": get_t(k).reshape(1)))

        layer_specs.append({
            "kv_shared": is_sh, "k_eq_v": is_kev, "has_ple": has_ple, "has_layer_scale": has_ls,
            "rope_profile_id": 1 if is_full else 0, "kv_src_layer": kv_src,
            "head_dim": l_hd, "num_kv_heads": l_nkv, "swa_window": 0 if is_full else swa_win,
        })

    base_rcfg = {
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False,
        "has_qk_norm": True, "has_post_norm": True, "use_layernorm": False,
        "has_norm_bias": False, "activation": "geglu", "rope_split_half": True,
    }
    recipes, layer_descs = _build_gemma4_layout_and_recipes(base_rcfg, layer_specs)
    config = {
        "vocab_size": vocab_size, "max_seq_len": seq_len, "hidden_dim": dim, "intermediate_dim": inter_max,
        "num_layers": n_layers, "num_heads": n_heads, "num_kv_heads": n_kv_local,
        "head_dim": hd_local, "rotary_dim": hd_local, "rms_norm_eps": rms_eps, "rope_theta": theta_local,
        "emb_scale": math.sqrt(float(dim)), "logit_softcap": logit_cap, "attn_softcap": 0.0,
        "shared_classifier": shared_cls, "rope_split_half": True, "llama3_rope_scale": False,
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False, "has_subnorm_weights": False,
        "activation": "geglu", "is_bitnet": False,
        "has_ple": has_ple, "ple_dim": ple_dim, "ple_vocab_size": ple_vocab,
        "ple_tok_scale": math.sqrt(float(ple_dim)) if has_ple else 1.0,
        "ple_proj_scale": 1.0 / math.sqrt(float(dim)),
        "ple_mix_scale": 1.0 / math.sqrt(2.0),
        "recipes": recipes, "rope_profiles": rope_profiles, "layer_descs": layer_descs,
        "arch_name": "gemma4", "tokenizer_bytes": tok_bytes,
        "_cleanup": lambda hs=handles: [h.close() for h in hs],
    }
    return config, specs


def _load_gemma4_gguf(g, meta, mget, max_seq_override):
    dim = int(mget("embedding_length"))
    n_layers = int(mget("block_count"))
    n_heads = int(mget("attention.head_count"))
    raw_nkv = mget("attention.head_count_kv", n_heads)
    nkv_per_layer = [int(x) for x in raw_nkv] if isinstance(raw_nkv, (list, tuple, np.ndarray)) else [int(raw_nkv)] * n_layers
    raw_ffn = mget("feed_forward_length")
    inter_max = max(int(x) for x in raw_ffn) if isinstance(raw_ffn, (list, tuple, np.ndarray)) else int(raw_ffn)
    hd_global = int(mget("attention.key_length", dim // n_heads))
    hd_local = int(mget("attention.key_length_swa", hd_global))
    rms_eps = float(mget("attention.layer_norm_rms_epsilon", 1e-6))
    native_seq = int(mget("context_length", 131072))
    seq_len = max_seq_override if max_seq_override > 0 else min(native_seq, 4096)
    emb_s = g.tensor_shape("token_embd.weight")
    vocab_size = int(emb_s[0]) if emb_s else len(meta.get("tokenizer.ggml.tokens", []))
    swa_win = int(mget("attention.sliding_window", 512) or 512)
    logit_cap = float(mget("final_logit_softcapping", 30.0) or 30.0)

    pat_raw = mget("attention.sliding_window_pattern", None)
    if isinstance(pat_raw, (list, tuple, np.ndarray)) and len(pat_raw) == n_layers:
        is_full_layer = [not bool(x) for x in pat_raw]
    else:
        pat_i = int(pat_raw) if (pat_raw is not None and int(pat_raw) >= 2) else 5
        is_full_layer = [((i + 1) % pat_i == 0) for i in range(n_layers)]

    theta_local = float(mget("rope.freq_base_swa", 10000.0) or 10000.0)
    theta_global = float(mget("rope.freq_base", 1000000.0) or 1000000.0)
    rot_local = int(mget("rope.dimension_count_swa", hd_local) or hd_local)
    rot_global = int(mget("rope.dimension_count", hd_global) or hd_global)
    if g.has_tensor("rope_freqs.weight"):
        rf = g.get_tensor("rope_freqs.weight").reshape(-1)
        active_pairs = int(np.sum(rf < 1e10))
        if 0 < active_pairs < (hd_global // 2):
            rot_global = active_pairs * 2
    global_rope_flags = QMX_ROPE_PROF_SPLIT_HALF | (QMX_ROPE_PROF_PROPORTIONAL if rot_global < hd_global else 0)
    rope_profiles = [
        {"theta": theta_local,  "scale_factor": 1.0, "rotary_dim": rot_local,  "freq_dim": hd_local,  "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_SPLIT_HALF},
        {"theta": theta_global, "scale_factor": 1.0, "rotary_dim": rot_global, "freq_dim": hd_global, "scale_type": QMX_ROPE_SCALE_NONE, "flags": global_rope_flags},
    ]

    num_shared = int(mget("attention.shared_kv_layers", 0) or 0)
    first_shared = max(0, n_layers - num_shared)
    last_donor = {False: 0xFFFF, True: 0xFFFF}
    for i in range(first_shared):
        if g.has_tensor(f"blk.{i}.attn_k.weight"):
            last_donor[is_full_layer[i]] = i

    ple_dim = int(mget("embedding_length_per_layer_input", 0) or 0)
    has_ple = (ple_dim > 0) and g.has_tensor("per_layer_token_embd.weight")
    ple_vocab = int(g.tensor_shape("per_layer_token_embd.weight")[0]) if has_ple else 0
    shared_cls = not g.has_tensor("output.weight")
    tok_bytes = build_tokenizer_from_gguf(meta, vocab_size)

    def _stream_2d(tname: str, chunk_rows: int = 2048):
        sh = g.tensor_shape(tname)
        return lambda k=tname, r=int(sh[0]), c=int(sh[1]), cr=chunk_rows: _ChunkedTensor2D(
            r, c, lambda: g.iter_tensor_rows(k, cr)
        )

    ple_proj_scale = 1.0 / math.sqrt(float(dim))
    if has_ple:
        pm_probe = g.get_tensor("per_layer_model_proj.weight")
        # llama.cpp convert_hf_to_gguf pre-scales per_layer_model_proj by 1/sqrt(dim) (std ~ 0.0006)
        if float(pm_probe.std()) < 0.005:
            ple_proj_scale = 1.0
        del pm_probe

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True,  QMX_PIN_LATENCY_SENS, _stream_2d("token_embd.weight", 4096)),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL,     lambda: g.get_tensor("output_norm.weight")),
    ]
    if not shared_cls:
        specs.append(("lm_head.weight", TID_LM_HEAD, 0xFFFF, True, QMX_PIN_STREAM_ONLY, _stream_2d("output.weight", 4096)))
    if has_ple:
        specs.extend([
            ("ple_emb.weight",       TID_PLE_EMB,       0xFFFF, True,  QMX_PIN_STREAM_ONLY,  _stream_2d("per_layer_token_embd.weight", 2048)),
            ("ple_proj.weight",      TID_PLE_PROJ,      0xFFFF, True,  QMX_PIN_LATENCY_SENS, lambda: g.get_tensor("per_layer_model_proj.weight")),
            ("ple_proj_norm.weight", TID_PLE_PROJ_NORM, 0xFFFF, False, QMX_PIN_CRITICAL,     lambda: g.get_tensor("per_layer_proj_norm.weight")),
        ])

    layer_specs = []
    for l in range(n_layers):
        bp = f"blk.{l}."
        is_full = is_full_layer[l]
        is_sh = (l >= first_shared) or (not g.has_tensor(f"{bp}attn_k.weight"))
        kv_src = last_donor[is_full] if is_sh else 0xFFFF
        is_kev = (not is_sh) and (not g.has_tensor(f"{bp}attn_v.weight"))
        ls_key = f"{bp}layer_output_scale.weight" if g.has_tensor(f"{bp}layer_output_scale.weight") else None
        has_ls = ls_key is not None
        l_hd = hd_global if is_full else hd_local
        l_nkv = nkv_per_layer[l]

        specs.extend([
            (f"blk.{l}.attn_norm",      TID_ATTN_NORM,      l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}attn_norm.weight": g.get_tensor(k)),
            (f"blk.{l}.attn_q",         TID_ATTN_Q,         l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_q.weight": g.get_tensor(k)),
            (f"blk.{l}.attn_q_norm",    TID_ATTN_Q_NORM,    l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}attn_q_norm.weight": g.get_tensor(k)),
        ])
        if not is_sh:
            specs.extend([
                (f"blk.{l}.attn_k",      TID_ATTN_K,      l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_k.weight": g.get_tensor(k)),
                (f"blk.{l}.attn_k_norm", TID_ATTN_K_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}attn_k_norm.weight": g.get_tensor(k)),
            ])
            if not is_kev:
                specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_v.weight": g.get_tensor(k)))
        specs.extend([
            (f"blk.{l}.attn_wo",        TID_ATTN_WO,        l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_output.weight": g.get_tensor(k)),
            (f"blk.{l}.attn_post_norm", TID_ATTN_POST_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}post_attention_norm.weight": g.get_tensor(k)),
            (f"blk.{l}.ffn_norm",       TID_FFN_NORM,       l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}ffn_norm.weight": g.get_tensor(k)),
            (f"blk.{l}.ffn_gate",       TID_FFN_GATE,       l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{bp}ffn_gate.weight": g.get_tensor(k)),
            (f"blk.{l}.ffn_up",         TID_FFN_UP,         l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{bp}ffn_up.weight": g.get_tensor(k)),
            (f"blk.{l}.ffn_down",       TID_FFN_DOWN,       l, True,  QMX_PIN_STREAM_ONLY,  lambda k=f"{bp}ffn_down.weight": g.get_tensor(k)),
            (f"blk.{l}.ffn_post_norm",  TID_FFN_POST_NORM,  l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}post_ffw_norm.weight": g.get_tensor(k)),
        ])
        if has_ple:
            specs.extend([
                (f"blk.{l}.ple_inp_gate",  TID_PLE_INP_GATE,  l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{bp}inp_gate.weight": g.get_tensor(k)),
                (f"blk.{l}.ple_proj_out",  TID_PLE_PROJ_OUT,  l, True,  QMX_PIN_LATENCY_SENS, lambda k=f"{bp}proj.weight": g.get_tensor(k)),
                (f"blk.{l}.ple_post_norm", TID_PLE_POST_NORM, l, False, QMX_PIN_CRITICAL,     lambda k=f"{bp}post_norm.weight": g.get_tensor(k)),
            ])
        if has_ls:
            specs.append((f"blk.{l}.layer_scale", TID_LAYER_SCALE, l, False, QMX_PIN_CRITICAL, lambda k=ls_key: g.get_tensor(k).reshape(1)))

        layer_specs.append({
            "kv_shared": is_sh, "k_eq_v": is_kev, "has_ple": has_ple, "has_layer_scale": has_ls,
            "rope_profile_id": 1 if is_full else 0, "kv_src_layer": kv_src,
            "head_dim": l_hd, "num_kv_heads": l_nkv, "swa_window": 0 if is_full else swa_win,
        })

    base_rcfg = {
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False,
        "has_qk_norm": True, "has_post_norm": True, "use_layernorm": False,
        "has_norm_bias": False, "activation": "geglu", "rope_split_half": True,
    }
    recipes, layer_descs = _build_gemma4_layout_and_recipes(base_rcfg, layer_specs)
    config = {
        "vocab_size": vocab_size, "max_seq_len": seq_len, "hidden_dim": dim, "intermediate_dim": inter_max,
        "num_layers": n_layers, "num_heads": n_heads, "num_kv_heads": nkv_per_layer[0],
        "head_dim": hd_local, "rotary_dim": rot_local, "rms_norm_eps": rms_eps, "rope_theta": theta_local,
        "emb_scale": math.sqrt(float(dim)), "logit_softcap": logit_cap, "attn_softcap": 0.0,
        "shared_classifier": shared_cls, "rope_split_half": True, "llama3_rope_scale": False,
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False, "has_subnorm_weights": False,
        "activation": "geglu", "is_bitnet": False,
        "has_ple": has_ple, "ple_dim": ple_dim, "ple_vocab_size": ple_vocab,
        "ple_tok_scale": math.sqrt(float(ple_dim)) if has_ple else 1.0,
        "ple_proj_scale": ple_proj_scale,
        "ple_mix_scale": 1.0 / math.sqrt(2.0),
        "recipes": recipes, "rope_profiles": rope_profiles, "layer_descs": layer_descs,
        "arch_name": "gemma4", "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def load_hf_safetensors(repo_or_dir: str, max_seq_override: int = 0):
    if os.path.isdir(repo_or_dir):
        model_dir = repo_or_dir
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            sys.exit("Error: install huggingface_hub (`pip install huggingface_hub`) for --hf")
        model_dir = snapshot_download(repo_id=repo_or_dir)

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Gemma-3 multimodal wraps text config under text_config
    text_cfg = cfg.get("text_config", cfg)

    archs = " ".join(cfg.get("architectures", [])).lower()
    model_type = str(text_cfg.get("model_type", cfg.get("model_type", ""))).lower()
    is_bitnet = ("bitnet" in archs) or ("bitnet" in model_type)
    is_gemma = ("gemma" in model_type) or ("gemma" in archs)
    is_gemma4 = ("gemma4" in model_type) or ("gemma4" in archs)
    is_gemma_plus1 = is_gemma and (not is_gemma4)

    hidden_act = str(text_cfg.get("hidden_act", text_cfg.get("hidden_activation", text_cfg.get("activation_function", "silu")))).lower()
    if "relu2" in hidden_act or "squared" in hidden_act:
        activation = "relu2"
    elif "gelu" in hidden_act:
        activation = "geglu"
    else:
        activation = "swiglu"

    rms_eps = float(text_cfg.get("rms_norm_eps", text_cfg.get("layer_norm_eps", 1e-5)))
    rope_theta = float(text_cfg.get("rope_theta", 10000.0))

    rope_scaling = text_cfg.get("rope_scaling")
    rope_scale_type = QMX_ROPE_SCALE_NONE
    rope_scale_factor = 1.0
    llama3_rope_scale = False
    if isinstance(rope_scaling, dict):
        rtype = str(rope_scaling.get("rope_type", rope_scaling.get("type", ""))).lower()
        rope_scale_factor = float(rope_scaling.get("factor", 1.0))
        if rtype == "llama3":
            rope_scale_type = QMX_ROPE_SCALE_LLAMA3
            llama3_rope_scale = True
        elif rtype == "linear":
            rope_scale_type = QMX_ROPE_SCALE_LINEAR
        elif rtype == "yarn":
            rope_scale_type = QMX_ROPE_SCALE_YARN

    dim = int(text_cfg["hidden_size"])
    n_layers = int(text_cfg["num_hidden_layers"])
    moe_num_experts = int(text_cfg.get("num_experts") or text_cfg.get("n_routed_experts") or text_cfg.get("num_local_experts") or 0)
    is_moe = (moe_num_experts >= 2)
    moe_top_k = int(text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k") or (2 if is_moe else 0))
    moe_exp_inter = int(text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size") or 0) if is_moe else 0
    moe_sh_inter = int(text_cfg.get("shared_expert_intermediate_size") or 0) if is_moe else 0
    if is_moe and moe_sh_inter == 0 and int(text_cfg.get("n_shared_experts") or 0) > 0:
        moe_sh_inter = int(text_cfg["n_shared_experts"]) * moe_exp_inter
    hidden_dim = int(text_cfg.get("intermediate_size") or moe_exp_inter)
    if is_moe:
        hidden_dim = max(hidden_dim, moe_exp_inter, moe_sh_inter)
    n_heads = int(text_cfg["num_attention_heads"])
    n_kv_heads = int(text_cfg.get("num_key_value_heads", n_heads))
    head_dim = int(text_cfg.get("head_dim", dim // n_heads))
    partial_rotary = float(text_cfg.get("partial_rotary_factor", 1.0))
    rotary_dim = int(head_dim * partial_rotary) & ~1
    if rotary_dim <= 0 or rotary_dim > head_dim:
        rotary_dim = head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    vocab_size = int(text_cfg["vocab_size"])
    native_seq_len = int(text_cfg.get("max_position_embeddings", 4096))
    seq_len = max_seq_override if max_seq_override > 0 else min(native_seq_len, 4096)

    st_files = sorted([os.path.join(model_dir, fn) for fn in os.listdir(model_dir) if fn.endswith(".safetensors")])
    if not st_files:
        sys.exit(f"Error: no .safetensors files found in {model_dir}")
    handles = [NativeSafeTensors(p) for p in st_files]
    key_to_handle = {}
    for h in handles:
        for k in h.keys():
            key_to_handle[k] = h

    if "model.language_model.embed_tokens.weight" in key_to_handle:
        prefix = "model.language_model."
    elif "language_model.model.embed_tokens.weight" in key_to_handle:
        prefix = "language_model.model."
    else:
        prefix = "model."
    if is_gemma4:
        return _load_gemma4_hf(model_dir, cfg, text_cfg, handles, key_to_handle, prefix, max_seq_override)

    def has_t(name: str) -> bool:
        return name in key_to_handle

    def get_t(name: str):
        h = key_to_handle.get(name)
        if h is None:
            return None
        return h.get_tensor(name).astype(np.float32)

    def get_norm_t(name: str):
        arr = get_t(name)
        if arr is not None and is_gemma_plus1:
            arr = arr + 1.0
        return arr

    fused_qkv = (not has_t(f"{prefix}layers.0.self_attn.q_proj.weight")) and has_t(f"{prefix}layers.0.self_attn.qkv_proj.weight")
    fused_gate_up = (not has_t(f"{prefix}layers.0.mlp.gate_proj.weight")) and has_t(f"{prefix}layers.0.mlp.gate_up_proj.weight")

    moe_first_layer = int(text_cfg.get("first_k_dense_replace") or 0) if is_moe else 0
    moe_dense_layers = set(int(x) for x in (text_cfg.get("mlp_only_layers") or [])) if is_moe else set()
    dec_sparse_step = int(text_cfg.get("decoder_sparse_step") or 1) if is_moe else 1
    if is_moe and dec_sparse_step > 1:
        for l_idx in range(n_layers):
            if ((l_idx + 1) % dec_sparse_step) != 0:
                moe_dense_layers.add(l_idx)
    if is_moe:
        for l_idx in range(moe_first_layer):
            moe_dense_layers.add(l_idx)
        probe_l = next((i for i in range(n_layers) if i not in moe_dense_layers), 0)
        p_lp = f"{prefix}layers.{probe_l}."
        if not (has_t(f"{p_lp}mlp.gate.weight") or has_t(f"{p_lp}block_sparse_moe.gate.weight")):
            is_moe = False

    moe_use_recipes = False
    moe_act_type = QMX_MOE_ACT_RELU2 if activation == "relu2" else (QMX_MOE_ACT_GEGLU if activation == "geglu" else QMX_MOE_ACT_SWIGLU)
    moe_flags = 0
    moe_route_scale = float(text_cfg.get("routed_scaling_factor") or 1.0)
    if is_moe:
        default_norm = ("mixtral" in model_type) or ("qwen3" in model_type) or ("deepseek" in model_type)
        if bool(text_cfg.get("norm_topk_prob", default_norm)):
            moe_flags |= QMX_MOE_FLAG_NORM_TOPK
        if str(text_cfg.get("scoring_func", "softmax")).lower() == "sigmoid":
            moe_flags |= QMX_MOE_FLAG_SIGMOID_GATE
        probe_l = next((i for i in range(n_layers) if i not in moe_dense_layers), 0)
        p_lp = f"{prefix}layers.{probe_l}."
        has_sh = (
            has_t(f"{p_lp}mlp.shared_expert.gate_proj.weight")
            or has_t(f"{p_lp}mlp.shared_experts.gate_proj.weight")
        )
        if has_sh:
            moe_flags |= QMX_MOE_FLAG_HAS_SHARED
            if moe_sh_inter == 0:
                sh_k = f"{p_lp}mlp.shared_expert.gate_proj.weight" if has_t(f"{p_lp}mlp.shared_expert.gate_proj.weight") else f"{p_lp}mlp.shared_experts.gate_proj.weight"
                moe_sh_inter = int(get_t(sh_k).shape[0])
                hidden_dim = max(hidden_dim, moe_sh_inter)
        else:
            moe_sh_inter = 0
        # Non-prefix dense layers need a 2-recipe RECIPE_TABLE (R0=dense, R1=MoE)
        expected_prefix = set(range(moe_first_layer))
        if moe_dense_layers != expected_prefix:
            moe_use_recipes = True
            moe_first_layer = 0

    has_qkv_bias = has_t(f"{prefix}layers.0.self_attn.q_proj.bias")
    has_o_bias = has_t(f"{prefix}layers.0.self_attn.o_proj.bias")
    has_qk_norm = has_t(f"{prefix}layers.0.self_attn.q_norm.weight") and has_t(f"{prefix}layers.0.self_attn.k_norm.weight")
    has_norm_bias = has_t(f"{prefix}layers.0.input_layernorm.bias")
    has_final_bias = has_t(f"{prefix}norm.bias")
    use_layernorm = has_norm_bias or ("gpt" in model_type)
    has_post_norm = has_t(f"{prefix}layers.0.pre_feedforward_layernorm.weight") and has_t(f"{prefix}layers.0.post_feedforward_layernorm.weight")

    logit_softcap = float(text_cfg.get("final_logit_softcapping") or 0.0)
    attn_softcap = float(text_cfg.get("attn_logit_softcapping") or 0.0)
    emb_scale = math.sqrt(float(dim)) if is_gemma else 1.0
    sliding_window = 0
    swa_pattern = 0
    raw_swa = text_cfg.get("sliding_window")
    if raw_swa and int(raw_swa) > 0:
        if is_gemma:
            sliding_window = int(raw_swa)
            pat = text_cfg.get("_sliding_window_pattern", text_cfg.get("sliding_window_pattern"))
            if pat is None and isinstance(text_cfg.get("layer_types"), list):
                for idx, lt in enumerate(text_cfg["layer_types"]):
                    if "full" in str(lt).lower():
                        pat = idx + 1
                        break
            if pat is not None and int(pat) >= 2:
                swa_pattern = min(int(pat), 255)
            elif "gemma3" in model_type or "gemma3" in archs:
                swa_pattern = 6
            else:
                swa_pattern = 2
        elif text_cfg.get("use_sliding_window", False):
            sliding_window = int(raw_swa)

    has_subnorm_weights = has_t(f"{prefix}layers.0.self_attn.inner_attn_ln.weight") and has_t(f"{prefix}layers.0.mlp.ffn_layernorm.weight")
    if has_subnorm_weights:
        is_bitnet = True

    lm_head_key = "language_model.lm_head.weight" if has_t("language_model.lm_head.weight") else "lm_head.weight"
    shared_classifier = (not has_t(lm_head_key)) or bool(text_cfg.get("tie_word_embeddings", False))

    tok_bytes = None
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tok_json_path):
        eff_bos = text_cfg.get("bos_token_id")
        eff_eos = text_cfg.get("eos_token_id")
        gen_cfg_path = os.path.join(model_dir, "generation_config.json")
        if os.path.exists(gen_cfg_path):
            try:
                with open(gen_cfg_path, "r", encoding="utf-8") as gf:
                    gcfg = json.load(gf)
                gb = gcfg.get("bos_token_id")
                ge = gcfg.get("eos_token_id")
                if isinstance(gb, list) and gb:
                    gb = gb[0]
                if isinstance(ge, list) and ge:
                    ge = ge[0]
                if gb is not None and (eff_bos is None or eff_bos == eff_eos):
                    eff_bos = gb
                if eff_eos is None and ge is not None:
                    eff_eos = ge
            except Exception:
                pass
        tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        if os.path.exists(tok_cfg_path):
            try:
                with open(tok_cfg_path, "r", encoding="utf-8") as tf:
                    tcfg = json.load(tf)
                bt = tcfg.get("bos_token")
                if isinstance(bt, dict):
                    bt = bt.get("content")
                if isinstance(bt, str) and bt:
                    with open(tok_json_path, "r", encoding="utf-8") as jf:
                        tj = json.load(jf)
                    tid_map = {}
                    for at in tj.get("added_tokens", []):
                        if isinstance(at, dict) and "content" in at and "id" in at:
                            tid_map[at["content"]] = int(at["id"])
                    if bt in tid_map and (eff_bos is None or eff_bos == eff_eos or tid_map[bt] != eff_bos):
                        eff_bos = tid_map[bt]
            except Exception:
                pass
        tok_bytes = build_tokenizer_from_hf_json(
            tok_json_path, vocab_size,
            cfg_bos=eff_bos,
            cfg_eos=eff_eos
        )

    def make_slice_loader(key: str, r0: int, r1: int):
        def _load():
            arr = get_t(key)
            return np.ascontiguousarray(arr[r0:r1, :])
        return _load

    specs = []
    specs.append(("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True, QMX_PIN_LATENCY_SENS, lambda: get_t(f"{prefix}embed_tokens.weight")))
    specs.append(("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL, lambda: get_norm_t(f"{prefix}norm.weight")))
    if has_final_bias:
        specs.append(("rms_final.bias", TID_RMS_FINAL_BIAS, 0xFFFF, False, QMX_PIN_CRITICAL, lambda: get_t(f"{prefix}norm.bias")))
    if not shared_classifier:
        specs.append(("lm_head.weight", TID_LM_HEAD, 0xFFFF, True, QMX_PIN_STREAM_ONLY, lambda: get_t(lm_head_key)))

    for l in range(n_layers):
        lp = f"{prefix}layers.{l}."
        specs.append((f"blk.{l}.attn_norm", TID_ATTN_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}input_layernorm.weight": get_norm_t(k)))
        if has_norm_bias:
            specs.append((f"blk.{l}.attn_norm_bias", TID_ATTN_NORM_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}input_layernorm.bias": get_t(k)))

        if fused_qkv:
            qk = f"{lp}self_attn.qkv_proj.weight"
            specs.append((f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, make_slice_loader(qk, 0, q_dim)))
            specs.append((f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, make_slice_loader(qk, q_dim, q_dim + kv_dim)))
            specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, make_slice_loader(qk, q_dim + kv_dim, q_dim + 2 * kv_dim)))
        else:
            specs.append((f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.q_proj.weight": get_t(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_q_bias", TID_ATTN_Q_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.q_proj.bias": get_t(k)))
            specs.append((f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.k_proj.weight": get_t(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_k_bias", TID_ATTN_K_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.k_proj.bias": get_t(k)))
            specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.v_proj.weight": get_t(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_v_bias", TID_ATTN_V_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.v_proj.bias": get_t(k)))

        if has_qk_norm:
            specs.append((f"blk.{l}.attn_q_norm", TID_ATTN_Q_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.q_norm.weight": get_norm_t(k)))
            specs.append((f"blk.{l}.attn_k_norm", TID_ATTN_K_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.k_norm.weight": get_norm_t(k)))
        if has_subnorm_weights:
            specs.append((f"blk.{l}.attn_subnorm", TID_ATTN_SUBNORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.inner_attn_ln.weight": get_t(k)))

        specs.append((f"blk.{l}.attn_wo", TID_ATTN_WO, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{lp}self_attn.o_proj.weight": get_t(k)))
        if has_o_bias:
            specs.append((f"blk.{l}.attn_o_bias", TID_ATTN_O_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}self_attn.o_proj.bias": get_t(k)))

        if has_post_norm:
            specs.append((f"blk.{l}.attn_post_norm", TID_ATTN_POST_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}post_attention_layernorm.weight": get_norm_t(k)))
            specs.append((f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}pre_feedforward_layernorm.weight": get_norm_t(k)))
        else:
            specs.append((f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}post_attention_layernorm.weight": get_norm_t(k)))
            if has_norm_bias:
                specs.append((f"blk.{l}.ffn_norm_bias", TID_FFN_NORM_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}post_attention_layernorm.bias": get_t(k)))

        if is_moe and (l not in moe_dense_layers):
            is_mixtral_keys = has_t(f"{lp}block_sparse_moe.gate.weight")
            r_key = f"{lp}block_sparse_moe.gate.weight" if is_mixtral_keys else f"{lp}mlp.gate.weight"
            rb_key = (
                f"{lp}block_sparse_moe.gate.bias" if has_t(f"{lp}block_sparse_moe.gate.bias")
                else (f"{lp}mlp.gate.bias" if has_t(f"{lp}mlp.gate.bias")
                      else (f"{lp}mlp.gate.e_score_correction_bias" if has_t(f"{lp}mlp.gate.e_score_correction_bias") else None))
            )
            specs.append((f"blk.{l}.moe_router", TID_MOE_ROUTER, l, True, QMX_PIN_CRITICAL, lambda k=r_key: get_t(k)))
            if rb_key:
                specs.append((f"blk.{l}.moe_router_bias", TID_MOE_ROUTER_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=rb_key: get_t(k)))

            def make_hf_bank(layer_p: str, role: str, mixtral_mode: bool, n_e: int):
                def _load():
                    if mixtral_mode:
                        suf = {"gate": "w1", "up": "w3", "down": "w2"}[role]
                        mats = [get_t(f"{layer_p}block_sparse_moe.experts.{e}.{suf}.weight") for e in range(n_e)]
                        return stack_expert_bank(mats)
                    if has_t(f"{layer_p}mlp.experts.0.gate_proj.weight"):
                        suf = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role]
                        mats = [get_t(f"{layer_p}mlp.experts.{e}.{suf}.weight") for e in range(n_e)]
                        return stack_expert_bank(mats)
                    if role in ("gate", "up") and has_t(f"{layer_p}mlp.experts.gate_up_proj"):
                        raw3d = get_t(f"{layer_p}mlp.experts.gate_up_proj")
                        if raw3d.shape[1] == 2 * moe_exp_inter:
                            sl = raw3d[:, :moe_exp_inter, :] if role == "gate" else raw3d[:, moe_exp_inter:, :]
                        else:
                            raw3d = np.transpose(raw3d, (0, 2, 1))
                            sl = raw3d[:, :moe_exp_inter, :] if role == "gate" else raw3d[:, moe_exp_inter:, :]
                        return stack_expert_bank_3d(sl)
                    if role == "down" and has_t(f"{layer_p}mlp.experts.down_proj"):
                        raw3d = get_t(f"{layer_p}mlp.experts.down_proj")
                        if raw3d.shape[1] != dim and raw3d.shape[2] == dim:
                            raw3d = np.transpose(raw3d, (0, 2, 1))
                        return stack_expert_bank_3d(raw3d)
                    raise RuntimeError(f"Unsupported HF MoE expert tensor naming under {layer_p}")
                return _load

            specs.append((f"blk.{l}.moe_gate", TID_MOE_GATE, l, True, QMX_PIN_STREAM_ONLY, make_hf_bank(lp, "gate", is_mixtral_keys, moe_num_experts)))
            specs.append((f"blk.{l}.moe_up",   TID_MOE_UP,   l, True, QMX_PIN_STREAM_ONLY, make_hf_bank(lp, "up",   is_mixtral_keys, moe_num_experts)))
            specs.append((f"blk.{l}.moe_down", TID_MOE_DOWN, l, True, QMX_PIN_STREAM_ONLY, make_hf_bank(lp, "down", is_mixtral_keys, moe_num_experts)))

            if (moe_flags & QMX_MOE_FLAG_HAS_SHARED) != 0:
                sh_p = f"{lp}mlp.shared_expert." if has_t(f"{lp}mlp.shared_expert.gate_proj.weight") else f"{lp}mlp.shared_experts."
                specs.append((f"blk.{l}.moe_sh_gate", TID_MOE_SH_GATE, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{sh_p}gate_proj.weight": get_t(k)))
                specs.append((f"blk.{l}.moe_sh_up",   TID_MOE_SH_UP,   l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{sh_p}up_proj.weight": get_t(k)))
                specs.append((f"blk.{l}.moe_sh_down", TID_MOE_SH_DOWN, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{sh_p}down_proj.weight": get_t(k)))
        else:
            if fused_gate_up:
                gk = f"{lp}mlp.gate_up_proj.weight"
                specs.append((f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, make_slice_loader(gk, 0, hidden_dim)))
                specs.append((f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, make_slice_loader(gk, hidden_dim, 2 * hidden_dim)))
            else:
                specs.append((f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{lp}mlp.gate_proj.weight": get_t(k)))
                specs.append((f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{lp}mlp.up_proj.weight": get_t(k)))

            if has_subnorm_weights:
                specs.append((f"blk.{l}.ffn_subnorm", TID_FFN_SUBNORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}mlp.ffn_layernorm.weight": get_t(k)))
            specs.append((f"blk.{l}.ffn_down", TID_FFN_DOWN, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{lp}mlp.down_proj.weight": get_t(k)))
        if has_post_norm:
            specs.append((f"blk.{l}.ffn_post_norm", TID_FFN_POST_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{lp}post_feedforward_layernorm.weight": get_norm_t(k)))

    config = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "hidden_dim": dim,
        "intermediate_dim": hidden_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "rope_scale_type": rope_scale_type,
        "rope_scale_factor": rope_scale_factor,
        "emb_scale": emb_scale,
        "logit_softcap": logit_softcap,
        "attn_softcap": attn_softcap,
        "sliding_window": sliding_window,
        "swa_pattern": swa_pattern,
        "shared_classifier": shared_classifier,
        "rope_split_half": True,
        "llama3_rope_scale": llama3_rope_scale,
        "has_qkv_bias": has_qkv_bias,
        "has_o_bias": has_o_bias,
        "has_qk_norm": has_qk_norm,
        "has_norm_bias": has_norm_bias,
        "has_post_norm": has_post_norm,
        "use_layernorm": use_layernorm,
        "has_subnorm": is_bitnet,
        "has_subnorm_weights": has_subnorm_weights,
        "activation": activation,
        "is_bitnet": is_bitnet,
        "is_moe": is_moe,
        "moe_num_experts": moe_num_experts,
        "moe_top_k": moe_top_k,
        "moe_expert_inter_dim": moe_exp_inter,
        "moe_shared_inter_dim": moe_sh_inter,
        "moe_first_layer": moe_first_layer,
        "moe_act_type": moe_act_type,
        "moe_flags": moe_flags,
        "moe_route_scale": moe_route_scale,
        "arch_name": model_type or "hf",
        "tokenizer_bytes": tok_bytes,
        "_cleanup": lambda hs=handles: [h.close() for h in hs],
    }
    if is_moe and moe_use_recipes:
        rec_dense = build_layer_recipe(dict(config, is_moe=False))
        rec_moe   = build_layer_recipe(dict(config, is_moe=True))
        config["recipes"] = [rec_dense, rec_moe]
        config["layer_descs"] = [
            {
                "recipe_id": 0 if (l_i in moe_dense_layers) else 1,
                "rope_profile_id": 0,
                "kv_src_layer": 0xFFFF,
                "head_dim": 0,
                "num_kv_heads": 0,
                "swa_window": QMX_SWA_INHERIT,
                "layer_flags": 0,
            }
            for l_i in range(n_layers)
        ]
    return config, specs


GGUF_MAGIC = b"GGUF"

GGUF_VAL_UINT8   = 0
GGUF_VAL_INT8    = 1
GGUF_VAL_UINT16  = 2
GGUF_VAL_INT16   = 3
GGUF_VAL_UINT32  = 4
GGUF_VAL_INT32   = 5
GGUF_VAL_FLOAT32 = 6
GGUF_VAL_BOOL    = 7
GGUF_VAL_STRING  = 8
GGUF_VAL_ARRAY   = 9
GGUF_VAL_UINT64  = 10
GGUF_VAL_INT64   = 11
GGUF_VAL_FLOAT64 = 12

_GGUF_SCALAR_FMTS = {
    GGUF_VAL_UINT8:   ("<B", 1, np.uint8),
    GGUF_VAL_INT8:    ("<b", 1, np.int8),
    GGUF_VAL_UINT16:  ("<H", 2, np.uint16),
    GGUF_VAL_INT16:   ("<h", 2, np.int16),
    GGUF_VAL_UINT32:  ("<I", 4, np.uint32),
    GGUF_VAL_INT32:   ("<i", 4, np.int32),
    GGUF_VAL_FLOAT32: ("<f", 4, np.float32),
    GGUF_VAL_BOOL:    ("<?", 1, np.bool_),
    GGUF_VAL_UINT64:  ("<Q", 8, np.uint64),
    GGUF_VAL_INT64:   ("<q", 8, np.int64),
    GGUF_VAL_FLOAT64: ("<d", 8, np.float64),
}

GGML_TYPE_F32    = 0
GGML_TYPE_F16    = 1
GGML_TYPE_Q4_0   = 2
GGML_TYPE_Q4_1   = 3
GGML_TYPE_Q5_0   = 6
GGML_TYPE_Q5_1   = 7
GGML_TYPE_Q8_0   = 8
GGML_TYPE_Q2_K   = 10
GGML_TYPE_Q3_K   = 11
GGML_TYPE_Q4_K   = 12
GGML_TYPE_Q5_K   = 13
GGML_TYPE_Q6_K   = 14
GGML_TYPE_Q8_K   = 15
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16   = 30

_GGML_TYPE_SPEC = {
    GGML_TYPE_F32:    ("F32",    1,   4),
    GGML_TYPE_F16:    ("F16",    1,   2),
    GGML_TYPE_BF16:   ("BF16",   1,   2),
    GGML_TYPE_Q4_0:   ("Q4_0",   32,  18),
    GGML_TYPE_Q4_1:   ("Q4_1",   32,  20),
    GGML_TYPE_Q5_0:   ("Q5_0",   32,  22),
    GGML_TYPE_Q5_1:   ("Q5_1",   32,  24),
    GGML_TYPE_Q8_0:   ("Q8_0",   32,  34),
    GGML_TYPE_Q2_K:   ("Q2_K",   256, 84),
    GGML_TYPE_Q3_K:   ("Q3_K",   256, 110),
    GGML_TYPE_Q4_K:   ("Q4_K",   256, 144),
    GGML_TYPE_Q5_K:   ("Q5_K",   256, 176),
    GGML_TYPE_Q6_K:   ("Q6_K",   256, 210),
    GGML_TYPE_Q8_K:   ("Q8_K",   256, 292),
    GGML_TYPE_IQ4_NL: ("IQ4_NL", 32,  18),
    GGML_TYPE_IQ4_XS: ("IQ4_XS", 256, 136),
}

_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}


def _gguf_read_exact(fp, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF in GGUF (wanted {n} bytes, got {len(data)})")
    return data


def _gguf_read_str(fp) -> str:
    slen = struct.unpack("<Q", _gguf_read_exact(fp, 8))[0]
    if slen > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {slen}")
    return _gguf_read_exact(fp, slen).decode("utf-8", errors="replace")


def _gguf_read_value(fp, vtype: int):
    if vtype == GGUF_VAL_STRING:
        return _gguf_read_str(fp)
    if vtype == GGUF_VAL_ARRAY:
        etype, count = struct.unpack("<IQ", _gguf_read_exact(fp, 12))
        if count > 4 * 1024 * 1024:
            raise ValueError(f"Unreasonable GGUF array length: {count}")
        if etype in _GGUF_SCALAR_FMTS:
            _, sz, np_dt = _GGUF_SCALAR_FMTS[etype]
            raw = _gguf_read_exact(fp, count * sz)
            return np.frombuffer(raw, dtype=np_dt).copy()
        if etype == GGUF_VAL_STRING:
            return [_gguf_read_str(fp) for _ in range(count)]
        return [_gguf_read_value(fp, etype) for _ in range(count)]
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, sz, _ = _GGUF_SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _gguf_read_exact(fp, sz))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _ggml_dequantize(raw: bytes, ggml_type: int, shape: tuple) -> np.ndarray:
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_BF16:
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_Q8_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        sc = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        qs = blk[:, 2:].view(np.int8).astype(np.float32)
        return (qs * sc).reshape(shape)
    if ggml_type == GGML_TYPE_Q4_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        sc = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        qs = blk[:, 2:]
        lo = (qs & 0x0F).astype(np.int32) - 8
        hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
        vals = np.concatenate((lo, hi), axis=1).astype(np.float32) * sc
        return vals.reshape(shape)
    if ggml_type == GGML_TYPE_Q4_1:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
        sc = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        mn = np.ascontiguousarray(blk[:, 2:4]).view(np.float16).astype(np.float32)
        qs = blk[:, 4:]
        lo = (qs & 0x0F).astype(np.float32)
        hi = ((qs >> 4) & 0x0F).astype(np.float32)
        vals = np.concatenate((lo, hi), axis=1) * sc + mn
        return vals.reshape(shape)
    if ggml_type == GGML_TYPE_Q5_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 22)
        d = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        qh = np.ascontiguousarray(blk[:, 2:6]).view(np.uint32)
        qs = blk[:, 6:22]
        bits = np.arange(16, dtype=np.uint32).reshape(1, 16)
        xh0 = (((qh >> bits) & 1) << 4).astype(np.int32)
        xh1 = (((qh >> (bits + 16)) & 1) << 4).astype(np.int32)
        lo = ((qs & 0x0F).astype(np.int32) | xh0) - 16
        hi = (((qs >> 4) & 0x0F).astype(np.int32) | xh1) - 16
        vals = np.concatenate((lo, hi), axis=1).astype(np.float32) * d
        return vals.reshape(shape)
    if ggml_type == GGML_TYPE_Q5_1:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 24)
        d = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        mn = np.ascontiguousarray(blk[:, 2:4]).view(np.float16).astype(np.float32)
        qh = np.ascontiguousarray(blk[:, 4:8]).view(np.uint32)
        qs = blk[:, 8:24]
        bits = np.arange(16, dtype=np.uint32).reshape(1, 16)
        xh0 = (((qh >> bits) & 1) << 4).astype(np.int32)
        xh1 = (((qh >> (bits + 16)) & 1) << 4).astype(np.int32)
        lo = ((qs & 0x0F).astype(np.int32) | xh0).astype(np.float32)
        hi = (((qs >> 4) & 0x0F).astype(np.int32) | xh1).astype(np.float32)
        vals = np.concatenate((lo, hi), axis=1) * d + mn
        return vals.reshape(shape)
    if ggml_type == GGML_TYPE_Q2_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84)
        nb = blk.shape[0]
        scales = blk[:, :16]
        qs = blk[:, 16:80].reshape(nb, 2, 1, 32)
        d = np.ascontiguousarray(blk[:, 80:82]).view(np.float16).astype(np.float32)
        dmin = np.ascontiguousarray(blk[:, 82:84]).view(np.float16).astype(np.float32)
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
        q = ((qs >> shifts) & 0x03).reshape(nb, 16, 16).astype(np.float32)
        dl = (d * (scales & 0x0F).astype(np.float32))[:, :, None]
        ml = (dmin * (scales >> 4).astype(np.float32))[:, :, None]
        return (dl * q - ml).reshape(shape)
    if ggml_type == GGML_TYPE_Q3_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 110)
        nb = blk.shape[0]
        hmask = blk[:, :32]
        qs = blk[:, 32:96].reshape(nb, 2, 1, 32)
        sc_raw = blk[:, 96:108]
        d = np.ascontiguousarray(blk[:, 108:110]).view(np.float16).astype(np.float32)
        s0 = (sc_raw[:, 0:4] & 0x0F) | ((sc_raw[:, 8:12] & 0x03) << 4)
        s1 = (sc_raw[:, 4:8] & 0x0F) | (((sc_raw[:, 8:12] >> 2) & 0x03) << 4)
        s2 = (sc_raw[:, 0:4] >> 4)   | (((sc_raw[:, 8:12] >> 4) & 0x03) << 4)
        s3 = (sc_raw[:, 4:8] >> 4)   | (((sc_raw[:, 8:12] >> 6) & 0x03) << 4)
        sc = np.concatenate((s0, s1, s2, s3), axis=1).astype(np.int32) - 32
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
        q_low = ((qs >> shifts) & 0x03).reshape(nb, 16, 16).astype(np.int32)
        h_bits = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
        q_hi = (((hmask[:, None, :] >> h_bits) & 1).reshape(nb, 16, 16).astype(np.int32) << 2) - 4
        q = (q_low + q_hi).astype(np.float32)
        dl = (d * sc.astype(np.float32))[:, :, None]
        return (dl * q).reshape(shape)
    if ggml_type == GGML_TYPE_Q4_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
        nb = blk.shape[0]
        d = np.ascontiguousarray(blk[:, 0:2]).view(np.float16).astype(np.float32)
        dmin = np.ascontiguousarray(blk[:, 2:4]).view(np.float16).astype(np.float32)
        sc_raw = blk[:, 4:16]
        qs = blk[:, 16:144].reshape(nb, 4, 32)
        sc_lo = sc_raw[:, 0:4] & 0x3F
        mn_lo = sc_raw[:, 4:8] & 0x3F
        sc_hi = (sc_raw[:, 8:12] & 0x0F) | ((sc_raw[:, 0:4] >> 6) << 4)
        mn_hi = (sc_raw[:, 8:12] >> 4)   | ((sc_raw[:, 4:8] >> 6) << 4)
        sc = np.concatenate((sc_lo, sc_hi), axis=1).astype(np.float32)
        mn = np.concatenate((mn_lo, mn_hi), axis=1).astype(np.float32)
        q = np.stack((qs & 0x0F, qs >> 4), axis=2).reshape(nb, 8, 32).astype(np.float32)
        dl = (d * sc)[:, :, None]
        ml = (dmin * mn)[:, :, None]
        return (dl * q - ml).reshape(shape)
    if ggml_type == GGML_TYPE_Q5_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 176)
        nb = blk.shape[0]
        d = np.ascontiguousarray(blk[:, 0:2]).view(np.float16).astype(np.float32)
        dmin = np.ascontiguousarray(blk[:, 2:4]).view(np.float16).astype(np.float32)
        sc_raw = blk[:, 4:16]
        qh = blk[:, 16:48]
        qs = blk[:, 48:176].reshape(nb, 4, 32)
        sc_lo = sc_raw[:, 0:4] & 0x3F
        mn_lo = sc_raw[:, 4:8] & 0x3F
        sc_hi = (sc_raw[:, 8:12] & 0x0F) | ((sc_raw[:, 0:4] >> 6) << 4)
        mn_hi = (sc_raw[:, 8:12] >> 4)   | ((sc_raw[:, 4:8] >> 6) << 4)
        sc = np.concatenate((sc_lo, sc_hi), axis=1).astype(np.float32)
        mn = np.concatenate((mn_lo, mn_hi), axis=1).astype(np.float32)
        q_low = np.stack((qs & 0x0F, qs >> 4), axis=2).reshape(nb, 8, 32)
        h_bits = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
        q_hi = ((qh[:, None, :] >> h_bits) & 1) << 4
        q = (q_low + q_hi).astype(np.float32)
        dl = (d * sc)[:, :, None]
        ml = (dmin * mn)[:, :, None]
        return (dl * q - ml).reshape(shape)
    if ggml_type == GGML_TYPE_Q6_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        nb = blk.shape[0]
        ql = blk[:, :128].reshape(nb, 2, 64)
        qh = blk[:, 128:192].reshape(nb, 2, 32)
        sc = blk[:, 192:208].view(np.int8).astype(np.float32)
        d = np.ascontiguousarray(blk[:, 208:210]).view(np.float16).astype(np.float32)
        q1 = ((ql[:, :, 0:32]  & 0x0F) | (((qh >> 0) & 0x03) << 4)).astype(np.int32) - 32
        q2 = ((ql[:, :, 32:64] & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.int32) - 32
        q3 = ((ql[:, :, 0:32]  >> 4)   | (((qh >> 4) & 0x03) << 4)).astype(np.int32) - 32
        q4 = ((ql[:, :, 32:64] >> 4)   | (((qh >> 6) & 0x03) << 4)).astype(np.int32) - 32
        q = np.concatenate((q1, q2, q3, q4), axis=2).reshape(nb, 16, 16).astype(np.float32)
        dl = (d * sc)[:, :, None]
        return (dl * q).reshape(shape)
    if ggml_type == GGML_TYPE_Q8_K:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 292)
        d = np.ascontiguousarray(blk[:, :4]).view(np.float32)
        qs = blk[:, 4:260].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)
    if ggml_type == GGML_TYPE_IQ4_NL:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = np.ascontiguousarray(blk[:, :2]).view(np.float16).astype(np.float32)
        qs = blk[:, 2:18]
        vals = np.concatenate((_IQ4_NL_LUT[qs & 0x0F], _IQ4_NL_LUT[qs >> 4]), axis=1) * d
        return vals.reshape(shape)
    if ggml_type == GGML_TYPE_IQ4_XS:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 136)
        nb = blk.shape[0]
        d = np.ascontiguousarray(blk[:, 0:2]).view(np.float16).astype(np.float32)
        sh = np.ascontiguousarray(blk[:, 2:4]).view(np.uint16)
        sl = blk[:, 4:8]
        qs = blk[:, 8:136].reshape(nb, 8, 16)
        ls_l = np.stack((sl & 0x0F, sl >> 4), axis=2).reshape(nb, 8).astype(np.int32)
        ls_h = (((sh >> (2 * np.arange(8, dtype=np.uint16).reshape(1, 8))) & 0x03) << 4).astype(np.int32)
        dl = (d * ((ls_l | ls_h) - 32).astype(np.float32))[:, :, None]
        vals = np.concatenate((_IQ4_NL_LUT[qs & 0x0F], _IQ4_NL_LUT[qs >> 4]), axis=2)
        return (dl * vals).reshape(shape)
    raise ValueError(f"Unsupported GGML tensor type ID: {ggml_type}")


class NativeGGUF:
    def __init__(self, path: str):
        self.path = path
        self.meta = {}
        self.tensors = {}
        with open(path, "rb") as fp:
            magic = _gguf_read_exact(fp, 4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
            version, tensor_count, kv_count = struct.unpack("<IQQ", _gguf_read_exact(fp, 20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version} in {path} (supported: v2, v3)")
            self.version = version

            for _ in range(kv_count):
                k = _gguf_read_str(fp)
                vtype = struct.unpack("<I", _gguf_read_exact(fp, 4))[0]
                self.meta[k] = _gguf_read_value(fp, vtype)

            for _ in range(tensor_count):
                name = _gguf_read_str(fp)
                n_dims = struct.unpack("<I", _gguf_read_exact(fp, 4))[0]
                dims = struct.unpack(f"<{n_dims}Q", _gguf_read_exact(fp, 8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", _gguf_read_exact(fp, 12))
                shape_rm = tuple(int(d) for d in reversed(dims))
                self.tensors[name] = {
                    "dims": dims,
                    "shape": shape_rm,
                    "type": ggml_type,
                    "offset": offset,
                }

            alignment = int(self.meta.get("general.alignment", 32) or 32)
            self.data_base = align_up(fp.tell(), alignment)

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def tensor_shape(self, name: str):
        info = self.tensors.get(name)
        return info["shape"] if info is not None else None

    def iter_tensor_rows(self, name: str, chunk_rows: int = 2048):
        info = self.tensors[name]
        shape = info["shape"]
        if len(shape) != 2:
            raise ValueError(f"iter_tensor_rows requires 2D tensor, got {shape} for '{name}'")
        rows, cols = int(shape[0]), int(shape[1])
        ggml_type = info["type"]
        if ggml_type not in _GGML_TYPE_SPEC:
            tname = _GGML_TYPE_NAMES.get(ggml_type, f"type={ggml_type}")
            raise ValueError(f"Unsupported GGUF tensor type {tname} for '{name}'")
        _, blk_elems, blk_bytes = _GGML_TYPE_SPEC[ggml_type]
        if (cols % blk_elems) != 0:
            raise ValueError(f"GGUF tensor '{name}' cols={cols} not divisible by block size {blk_elems}")
        row_bytes = (cols // blk_elems) * blk_bytes
        chunk_rows = max(TILE_ROWS, (int(chunk_rows) // TILE_ROWS) * TILE_ROWS)
        with open(self.path, "rb") as fp:
            fp.seek(self.data_base + info["offset"])
            r0 = 0
            while r0 < rows:
                take = min(chunk_rows, rows - r0)
                raw = _gguf_read_exact(fp, take * row_bytes)
                yield r0, _ggml_dequantize(raw, ggml_type, (take, cols))
                r0 += take

    def get_tensor(self, name: str) -> np.ndarray:
        info = self.tensors.get(name)
        if info is None:
            return None
        ggml_type = info["type"]
        if ggml_type not in _GGML_TYPE_SPEC:
            tname = _GGML_TYPE_NAMES.get(ggml_type, f"type_{ggml_type}")
            raise ValueError(
                f"Unsupported GGUF tensor quantization '{tname}' (id={ggml_type}) in '{name}'. "
                f"Ultra-low-bit codebook types (IQ1/IQ2/IQ3/TQ/MXFP4) are intentionally not re-quantized "
                f"to avoid double quality loss. Please use BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, "
                f"or pack directly from HuggingFace SafeTensors (--hf)."
            )
        _, blk_elems, blk_bytes = _GGML_TYPE_SPEC[ggml_type]
        shape = info["shape"]
        n_elems = 1
        for d in shape:
            n_elems *= d
        if (n_elems % blk_elems) != 0:
            raise ValueError(f"GGUF tensor '{name}' elements ({n_elems}) not divisible by block size {blk_elems}")
        byte_size = (n_elems // blk_elems) * blk_bytes
        with open(self.path, "rb") as fp:
            fp.seek(self.data_base + info["offset"])
            raw = _gguf_read_exact(fp, byte_size)
        return _ggml_dequantize(raw, ggml_type, shape)


def _parse_imatrix_gguf(path: str) -> dict:
    g = NativeGGUF(path)
    out = {}
    for tname in g.tensors.keys():
        if tname.endswith(".in_sum2"):
            base = tname[:-8]
            arr = g.get_tensor(tname).reshape(-1)
            cnt_name = base + ".counts"
            if g.has_tensor(cnt_name):
                cnt = g.get_tensor(cnt_name).reshape(-1)
                if cnt.size == arr.size:
                    arr = np.where(cnt > 0.0, arr / cnt, 0.0).astype(np.float32)
                elif cnt.size >= 1 and float(cnt[0]) > 0.0:
                    arr = (arr / float(cnt[0])).astype(np.float32)
            out[base] = arr
    if not out:
        for tname in g.tensors.keys():
            if not tname.endswith(".counts"):
                out[tname] = g.get_tensor(tname).reshape(-1)
    return out


def build_tokenizer_from_gguf(meta: dict, vocab_size: int) -> bytes:
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        return None
    tok_model = str(meta.get("tokenizer.ggml.model", "")).lower()
    is_byte_level = (tok_model == "gpt2")
    tok_pre = str(meta.get("tokenizer.ggml.pre", "")).lower()
    split_digits = is_byte_level and ("qwen" in tok_pre or "deepseek" in tok_pre or "command-r" in tok_pre)
    u2b = _gpt2_bytes_to_unicode() if is_byte_level else None
    tok_types = meta.get("tokenizer.ggml.token_type")
    if tok_types is not None:
        tok_types = np.asarray(tok_types, dtype=np.int32).reshape(-1)

    bos_id = int(meta.get("tokenizer.ggml.bos_token_id", -1))
    eos_id = int(meta.get("tokenizer.ggml.eos_token_id", -1))
    eot_id = int(meta.get("tokenizer.ggml.eot_token_id", -1))

    str_to_id = {}
    n_tok = len(tokens)
    eff_vocab = max(vocab_size, n_tok)
    for i, s in enumerate(tokens):
        str_to_id[s] = i
        if (bos_id < 0 or bos_id == eos_id) and s in ("<s>", "<|begin_of_text|>", "<bos>", "<\uff5cbegin\u2581of\u2581sentence\uff5c>"):
            bos_id = i
        elif eos_id < 0 and s in ("</s>", "<|end_of_text|>", "<|endoftext|>", "<eos>", "<\uff5cend\u2581of\u2581sentence\uff5c>"):
            eos_id = i
        elif eot_id < 0 and s in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<turn|>", "<|end|>"):
            eot_id = i
    if eos_id < 0:
        eos_id = eot_id if eot_id >= 0 else 2

    def gguf_piece_to_bytes(piece_str: str, is_special: bool) -> bytes:
        if piece_str == "":
            return b""
        if is_special or (piece_str.startswith("<|") and piece_str.endswith("|>")) or piece_str in (
            "<s>", "</s>", "<unk>", "<pad>", "<bos>", "<eos>",
            "<start_of_turn>", "<end_of_turn>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<think>", "</think>",
        ):
            return piece_str.encode("utf-8")
        if piece_str.startswith("<0x") and piece_str.endswith(">") and len(piece_str) == 6:
            try:
                return bytes([int(piece_str[3:5], 16)])
            except ValueError:
                return piece_str.encode("utf-8")
        if is_byte_level and u2b is not None:
            out_b = bytearray()
            for ch in piece_str:
                if ch in u2b:
                    out_b.append(u2b[ch])
                else:
                    out_b.extend(ch.encode("utf-8"))
            return bytes(out_b)
        return piece_str.replace("▁", " ").replace("Ġ", " ").encode("utf-8")

    vocab_pieces = []
    bytes_to_id = {}
    for i in range(eff_vocab):
        raw_s = tokens[i] if i < n_tok else ""
        is_sp = (tok_types is not None and i < tok_types.shape[0] and int(tok_types[i]) in (3, 4))
        pb = gguf_piece_to_bytes(raw_s, is_sp)
        vocab_pieces.append(pb)
        if pb and not is_sp and pb not in bytes_to_id:
            bytes_to_id[pb] = i

    merges_tuples = []
    seen_pairs = set()
    raw_merges = meta.get("tokenizer.ggml.merges")
    if raw_merges:
        for rank, m in enumerate(raw_merges):
            if not isinstance(m, str):
                continue
            parts = m.split(" ", 1)
            if len(parts) != 2:
                continue
            p1, p2 = parts[0], parts[1]
            id1 = str_to_id.get(p1)
            id2 = str_to_id.get(p2)
            idt = str_to_id.get(p1 + p2)
            if id1 is not None and id2 is not None and idt is not None:
                pk = (id1 << 32) | id2
                if pk not in seen_pairs:
                    seen_pairs.add(pk)
                    merges_tuples.append((id1, id2, idt, rank))
    else:
        scores = meta.get("tokenizer.ggml.scores")
        if scores is not None:
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
            cands = []
            for tid in range(min(n_tok, scores.shape[0])):
                p_bytes = vocab_pieces[tid]
                raw_s = tokens[tid]
                is_sp = (tok_types is not None and tid < tok_types.shape[0] and int(tok_types[tid]) in (3, 4))
                if is_sp or len(p_bytes) < 2 or raw_s.startswith("<0x"):
                    continue
                sc = float(scores[tid])
                for split in range(1, len(p_bytes)):
                    lid = bytes_to_id.get(p_bytes[:split])
                    rid = bytes_to_id.get(p_bytes[split:])
                    if lid is not None and rid is not None:
                        cands.append((-sc, lid, rid, tid))
            cands.sort(key=lambda x: x[0])
            for rank, (_, lid, rid, tid) in enumerate(cands):
                pk = (lid << 32) | rid
                if pk not in seen_pairs:
                    seen_pairs.add(pk)
                    merges_tuples.append((lid, rid, tid, rank))

    return serialize_qmx_tokenizer(vocab_pieces[:vocab_size], merges_tuples, bos_id, eos_id, eot_id, is_byte_level, split_digits=split_digits)


def load_gguf(gguf_path: str, max_seq_override: int = 0):
    g = NativeGGUF(gguf_path)
    meta = g.meta
    arch = str(meta.get("general.architecture", "llama")).lower()
    is_bitnet = ("bitnet" in arch)
    is_gemma = ("gemma" in arch)
    if arch == "gemma4":
        return _load_gemma4_gguf(g, meta, lambda k, d=None: meta.get(f"{arch}.{k}", d), max_seq_override)

    def mget(suffix: str, default=None):
        key = f"{arch}.{suffix}"
        if key in meta:
            return meta[key]
        if f"llama.{suffix}" in meta:
            return meta[f"llama.{suffix}"]
        return default

    split_cnt = int(meta.get("split.count", 1) or 1)
    if split_cnt > 1:
        raise RuntimeError(
            f"GGUF '{gguf_path}' is a multi-part split file (part "
            f"{int(meta.get('split.no', 0) or 0) + 1}/{split_cnt}). "
            f"Merge shards first with 'llama-gguf-split --merge' or pack directly from HuggingFace (--hf)."
        )

    gtype = str(meta.get("general.type", "")).lower()
    if gtype == "mmproj" or "clip" in arch or "mmproj" in os.path.basename(gguf_path).lower():
        raise RuntimeError(
            f"GGUF '{gguf_path}' is a multimodal projector (mmproj/clip), not a standalone LLM cartridge."
        )

    emb_shape = g.tensor_shape("token_embd.weight")
    if emb_shape is None or len(emb_shape) != 2:
        if "mtp" in os.path.basename(gguf_path).lower() or any("mtp" in k for k in g.tensors):
            raise RuntimeError(
                f"GGUF '{gguf_path}' is an auxiliary MTP (Multi-Token Prediction) sidecar file, "
                f"not a standalone LLM model."
            )
        raise RuntimeError(f"GGUF '{gguf_path}' is missing 2D tensor 'token_embd.weight'")

    unsupported = {}
    for tname, tinfo in g.tensors.items():
        if tname in ("token_embd.weight", "output.weight", "output_norm.weight", "output_norm.bias") or tname.startswith("blk."):
            tid = tinfo["type"]
            if tid not in _GGML_TYPE_SPEC:
                label = _GGML_TYPE_NAMES.get(tid, f"id={tid}")
                unsupported[label] = unsupported.get(label, 0) + 1
    if unsupported:
        summary = ", ".join(f"{k} ({v} tensors)" for k, v in sorted(unsupported.items()))
        raise RuntimeError(
            f"GGUF '{gguf_path}' uses unsupported tensor quantization(s): {summary}. "
            f"Re-quantizing ultra-low-bit codebook types (IQ1/IQ2/IQ3/TQ/MXFP4) into QMX degrades quality. "
            f"Recommended GGUF sources: BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K, IQ4_XS/NL "
            f"(including Unsloth UD-Q4_K/Q5_K/Q6_K/Q8_K/IQ4_*), or pack directly with --hf."
        )

    vocab_size = int(emb_shape[0])
    dim = int(mget("embedding_length", emb_shape[1]))
    hidden_dim = int(mget("feed_forward_length", 0))
    n_layers = int(mget("block_count", 0))
    n_heads = int(mget("attention.head_count", 0))
    n_kv_heads = int(mget("attention.head_count_kv", n_heads))
    raw_key_len = mget("attention.key_length", None)
    if raw_key_len is not None and int(raw_key_len) > 0:
        head_dim = int(raw_key_len)
    else:
        qs0 = g.tensor_shape("blk.0.attn_q.weight")
        if qs0 is not None and n_heads > 0 and (int(qs0[0]) % n_heads) == 0:
            head_dim = int(qs0[0]) // n_heads
        else:
            head_dim = dim // n_heads if n_heads > 0 else 0
    rotary_dim = int(mget("rope.dimension_count", head_dim))
    if rotary_dim <= 0 or rotary_dim > head_dim:
        rotary_dim = head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    moe_num_experts = int(mget("expert_count", 0) or 0)
    is_moe = (moe_num_experts >= 2)
    moe_top_k = int(mget("expert_used_count", 2 if is_moe else 0) or 0)
    moe_first_layer = int(mget("leading_dense_block_count", 0) or 0) if is_moe else 0
    moe_exp_inter = int(mget("expert_feed_forward_length", 0) or 0) if is_moe else 0
    moe_sh_inter = int(mget("expert_shared_feed_forward_length", 0) or 0) if is_moe else 0
    if is_moe:
        probe_l = moe_first_layer if moe_first_layer < n_layers else 0
        if moe_exp_inter <= 0:
            ex_s = g.tensor_shape(f"blk.{probe_l}.ffn_gate_exps.weight") or g.tensor_shape(f"blk.{probe_l}.ffn_gate.0.weight")
            if ex_s is not None:
                moe_exp_inter = int(ex_s[1] if len(ex_s) == 3 else ex_s[0])
        if moe_sh_inter <= 0:
            sh_s = g.tensor_shape(f"blk.{probe_l}.ffn_gate_shexp.weight")
            if sh_s is not None:
                moe_sh_inter = int(sh_s[0])
            elif int(mget("expert_shared_count", 0) or 0) > 0:
                moe_sh_inter = int(mget("expert_shared_count")) * moe_exp_inter

    if hidden_dim <= 0:
        gs = g.tensor_shape("blk.0.ffn_gate.weight") or g.tensor_shape("blk.0.ffn_up.weight")
        if gs is not None:
            hidden_dim = int(gs[0])
        else:
            fgu = g.tensor_shape("blk.0.ffn_gate_up.weight")
            if fgu is not None:
                hidden_dim = int(fgu[0]) // 2
    if is_moe:
        hidden_dim = max(hidden_dim, moe_exp_inter, moe_sh_inter)

    native_seq_len = int(mget("context_length", 4096))
    seq_len = max_seq_override if max_seq_override > 0 else min(native_seq_len, 4096)

    rms_eps = float(mget("attention.layer_norm_rms_epsilon", mget("attention.layer_norm_epsilon", 1e-5)))
    rope_theta = float(mget("rope.freq_base", 10000.0))

    rope_scale_type = QMX_ROPE_SCALE_NONE
    rope_scale_factor = float(mget("rope.scaling.factor", 1.0) or 1.0)
    llama3_rope_scale = False
    rs_str = str(mget("rope.scaling.type", "")).lower()
    if rs_str == "linear":
        rope_scale_type = QMX_ROPE_SCALE_LINEAR
    elif rs_str == "yarn":
        rope_scale_type = QMX_ROPE_SCALE_YARN
    elif rs_str == "llama3":
        rope_scale_type = QMX_ROPE_SCALE_LLAMA3
        llama3_rope_scale = True

    if is_bitnet:
        activation = "relu2"
    elif is_gemma:
        activation = "geglu"
    else:
        activation = "swiglu"

    neox_archs = (
        "qwen2", "qwen3", "qwen2moe", "qwen3moe", "olmoe", "phi3", "gemma", "gemma2", "gemma3", "gemma4",
        "gptneox", "stablelm", "starcoder2", "falcon", "olmo2", "smollm3",
    )
    rope_split_half = (arch in neox_archs)

    moe_act_type = QMX_MOE_ACT_RELU2 if activation == "relu2" else (QMX_MOE_ACT_GEGLU if activation == "geglu" else QMX_MOE_ACT_SWIGLU)
    moe_flags = 0
    moe_route_scale = float(mget("expert_weights_scale", 1.0) or 1.0)
    moe_dense_layers = set()
    moe_use_recipes = False
    if is_moe:
        default_norm = ("mixtral" in arch) or ("qwen3" in arch) or ("deepseek" in arch)
        if bool(mget("expert_weights_norm", default_norm)):
            moe_flags |= QMX_MOE_FLAG_NORM_TOPK
        if int(mget("expert_gating_func", 1) or 1) == 2:
            moe_flags |= QMX_MOE_FLAG_SIGMOID_GATE
        for l_idx in range(n_layers):
            bp_i = f"blk.{l_idx}."
            if not (g.has_tensor(f"{bp_i}ffn_gate_inp.weight")):
                moe_dense_layers.add(l_idx)
        probe_l = next((i for i in range(n_layers) if i not in moe_dense_layers), 0)
        if g.has_tensor(f"blk.{probe_l}.ffn_gate_shexp.weight"):
            moe_flags |= QMX_MOE_FLAG_HAS_SHARED
            if moe_sh_inter <= 0:
                moe_sh_inter = int(g.tensor_shape(f"blk.{probe_l}.ffn_gate_shexp.weight")[0])
                hidden_dim = max(hidden_dim, moe_sh_inter)
        else:
            moe_sh_inter = 0
        if moe_dense_layers != set(range(moe_first_layer)):
            if len(moe_dense_layers) == n_layers:
                is_moe = False
            else:
                moe_use_recipes = True
                moe_first_layer = 0

    fused_qkv = (not g.has_tensor("blk.0.attn_q.weight")) and g.has_tensor("blk.0.attn_qkv.weight")
    fused_gate_up = (not g.has_tensor("blk.0.ffn_gate.weight")) and g.has_tensor("blk.0.ffn_gate_up.weight")

    has_qkv_bias = g.has_tensor("blk.0.attn_q.bias")
    has_o_bias = g.has_tensor("blk.0.attn_output.bias")
    has_qk_norm = g.has_tensor("blk.0.attn_q_norm.weight") and g.has_tensor("blk.0.attn_k_norm.weight")
    has_norm_bias = g.has_tensor("blk.0.attn_norm.bias")
    has_final_bias = g.has_tensor("output_norm.bias")
    use_layernorm = has_norm_bias or ("gpt" in arch)
    has_post_norm = g.has_tensor("blk.0.post_attention_norm.weight") and g.has_tensor("blk.0.post_ffw_norm.weight")
    has_subnorm_weights = g.has_tensor("blk.0.attn_sub_norm.weight") and g.has_tensor("blk.0.ffn_sub_norm.weight")
    if has_subnorm_weights:
        is_bitnet = True

    logit_softcap = float(mget("final_logit_softcapping", 0.0) or 0.0)
    attn_softcap = float(mget("attn_logit_softcapping", 0.0) or 0.0)
    emb_scale = math.sqrt(float(dim)) if is_gemma else 1.0
    raw_swa = int(mget("attention.sliding_window", 0) or 0)
    sliding_window = raw_swa if raw_swa > 0 else 0
    swa_pattern = 0
    if sliding_window > 0 and is_gemma:
        pat = mget("attention.sliding_window_pattern", None)
        if pat is not None and int(pat) >= 2:
            swa_pattern = min(int(pat), 255)
        elif "gemma3" in arch:
            swa_pattern = 6
        else:
            swa_pattern = 2

    shared_classifier = not g.has_tensor("output.weight")
    tok_bytes = build_tokenizer_from_gguf(meta, vocab_size)

    def make_slice(key: str, r0: int, r1: int):
        def _load():
            arr = g.get_tensor(key)
            return np.ascontiguousarray(arr[r0:r1, :])
        return _load

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True, QMX_PIN_LATENCY_SENS, lambda: g.get_tensor("token_embd.weight")),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL, lambda: g.get_tensor("output_norm.weight")),
    ]
    if has_final_bias:
        specs.append(("rms_final.bias", TID_RMS_FINAL_BIAS, 0xFFFF, False, QMX_PIN_CRITICAL, lambda: g.get_tensor("output_norm.bias")))
    if not shared_classifier:
        specs.append(("lm_head.weight", TID_LM_HEAD, 0xFFFF, True, QMX_PIN_STREAM_ONLY, lambda: g.get_tensor("output.weight")))

    for l in range(n_layers):
        bp = f"blk.{l}."
        specs.append((f"blk.{l}.attn_norm", TID_ATTN_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_norm.weight": g.get_tensor(k)))
        if has_norm_bias:
            specs.append((f"blk.{l}.attn_norm_bias", TID_ATTN_NORM_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_norm.bias": g.get_tensor(k)))

        if fused_qkv:
            qk = f"{bp}attn_qkv.weight"
            specs.append((f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, make_slice(qk, 0, q_dim)))
            specs.append((f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, make_slice(qk, q_dim, q_dim + kv_dim)))
            specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, make_slice(qk, q_dim + kv_dim, q_dim + 2 * kv_dim)))
        else:
            specs.append((f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_q.weight": g.get_tensor(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_q_bias", TID_ATTN_Q_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_q.bias": g.get_tensor(k)))
            specs.append((f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_k.weight": g.get_tensor(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_k_bias", TID_ATTN_K_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_k.bias": g.get_tensor(k)))
            specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_v.weight": g.get_tensor(k)))
            if has_qkv_bias:
                specs.append((f"blk.{l}.attn_v_bias", TID_ATTN_V_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_v.bias": g.get_tensor(k)))

        if has_qk_norm:
            specs.append((f"blk.{l}.attn_q_norm", TID_ATTN_Q_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_q_norm.weight": g.get_tensor(k)))
            specs.append((f"blk.{l}.attn_k_norm", TID_ATTN_K_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_k_norm.weight": g.get_tensor(k)))
        if has_subnorm_weights:
            specs.append((f"blk.{l}.attn_subnorm", TID_ATTN_SUBNORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_sub_norm.weight": g.get_tensor(k)))

        specs.append((f"blk.{l}.attn_wo", TID_ATTN_WO, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}attn_output.weight": g.get_tensor(k)))
        if has_o_bias:
            specs.append((f"blk.{l}.attn_o_bias", TID_ATTN_O_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}attn_output.bias": g.get_tensor(k)))
        if has_post_norm:
            specs.append((f"blk.{l}.attn_post_norm", TID_ATTN_POST_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}post_attention_norm.weight": g.get_tensor(k)))

        specs.append((f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}ffn_norm.weight": g.get_tensor(k)))
        if has_norm_bias:
            specs.append((f"blk.{l}.ffn_norm_bias", TID_FFN_NORM_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}ffn_norm.bias": g.get_tensor(k)))

        if is_moe and (l not in moe_dense_layers):
            specs.append((f"blk.{l}.moe_router", TID_MOE_ROUTER, l, True, QMX_PIN_CRITICAL, lambda k=f"{bp}ffn_gate_inp.weight": g.get_tensor(k)))
            rb_k = f"{bp}ffn_gate_inp.bias" if g.has_tensor(f"{bp}ffn_gate_inp.bias") else (f"{bp}exp_probs_b.bias" if g.has_tensor(f"{bp}exp_probs_b.bias") else None)
            if rb_k:
                specs.append((f"blk.{l}.moe_router_bias", TID_MOE_ROUTER_BIAS, l, False, QMX_PIN_CRITICAL, lambda k=rb_k: g.get_tensor(k)))

            def make_gguf_bank(layer_p: str, role: str, n_e: int):
                def _load():
                    k3d = f"{layer_p}ffn_{role}_exps.weight"
                    if g.has_tensor(k3d):
                        return stack_expert_bank_3d(g.get_tensor(k3d))
                    mats = [g.get_tensor(f"{layer_p}ffn_{role}.{e}.weight") for e in range(n_e)]
                    return stack_expert_bank(mats)
                return _load

            specs.append((f"blk.{l}.moe_gate", TID_MOE_GATE, l, True, QMX_PIN_STREAM_ONLY, make_gguf_bank(bp, "gate", moe_num_experts)))
            specs.append((f"blk.{l}.moe_up",   TID_MOE_UP,   l, True, QMX_PIN_STREAM_ONLY, make_gguf_bank(bp, "up",   moe_num_experts)))
            specs.append((f"blk.{l}.moe_down", TID_MOE_DOWN, l, True, QMX_PIN_STREAM_ONLY, make_gguf_bank(bp, "down", moe_num_experts)))

            if (moe_flags & QMX_MOE_FLAG_HAS_SHARED) != 0:
                specs.append((f"blk.{l}.moe_sh_gate", TID_MOE_SH_GATE, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}ffn_gate_shexp.weight": g.get_tensor(k)))
                specs.append((f"blk.{l}.moe_sh_up",   TID_MOE_SH_UP,   l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}ffn_up_shexp.weight": g.get_tensor(k)))
                specs.append((f"blk.{l}.moe_sh_down", TID_MOE_SH_DOWN, l, True, QMX_PIN_LATENCY_SENS, lambda k=f"{bp}ffn_down_shexp.weight": g.get_tensor(k)))
        else:
            if fused_gate_up:
                gk = f"{bp}ffn_gate_up.weight"
                specs.append((f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, make_slice(gk, 0, hidden_dim)))
                specs.append((f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, make_slice(gk, hidden_dim, 2 * hidden_dim)))
            else:
                specs.append((f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{bp}ffn_gate.weight": g.get_tensor(k)))
                specs.append((f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{bp}ffn_up.weight": g.get_tensor(k)))

            if has_subnorm_weights:
                specs.append((f"blk.{l}.ffn_subnorm", TID_FFN_SUBNORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}ffn_sub_norm.weight": g.get_tensor(k)))
            specs.append((f"blk.{l}.ffn_down", TID_FFN_DOWN, l, True, QMX_PIN_STREAM_ONLY, lambda k=f"{bp}ffn_down.weight": g.get_tensor(k)))
        if has_post_norm:
            specs.append((f"blk.{l}.ffn_post_norm", TID_FFN_POST_NORM, l, False, QMX_PIN_CRITICAL, lambda k=f"{bp}post_ffw_norm.weight": g.get_tensor(k)))

    config = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "hidden_dim": dim,
        "intermediate_dim": hidden_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "rms_norm_eps": rms_eps,
        "rope_theta": rope_theta,
        "rope_scale_type": rope_scale_type,
        "rope_scale_factor": rope_scale_factor,
        "emb_scale": emb_scale,
        "logit_softcap": logit_softcap,
        "attn_softcap": attn_softcap,
        "sliding_window": sliding_window,
        "swa_pattern": swa_pattern,
        "shared_classifier": shared_classifier,
        "rope_split_half": rope_split_half,
        "llama3_rope_scale": llama3_rope_scale,
        "has_qkv_bias": has_qkv_bias,
        "has_o_bias": has_o_bias,
        "has_qk_norm": has_qk_norm,
        "has_norm_bias": has_norm_bias,
        "has_post_norm": has_post_norm,
        "use_layernorm": use_layernorm,
        "has_subnorm": is_bitnet,
        "has_subnorm_weights": has_subnorm_weights,
        "activation": activation,
        "is_bitnet": is_bitnet,
        "is_moe": is_moe,
        "moe_num_experts": moe_num_experts,
        "moe_top_k": moe_top_k,
        "moe_expert_inter_dim": moe_exp_inter,
        "moe_shared_inter_dim": moe_sh_inter,
        "moe_first_layer": moe_first_layer,
        "moe_act_type": moe_act_type,
        "moe_flags": moe_flags,
        "moe_route_scale": moe_route_scale,
        "arch_name": arch or "llama",
        "tokenizer_bytes": tok_bytes,
    }
    if is_moe and moe_use_recipes:
        rec_dense = build_layer_recipe(dict(config, is_moe=False))
        rec_moe   = build_layer_recipe(dict(config, is_moe=True))
        config["recipes"] = [rec_dense, rec_moe]
        config["layer_descs"] = [
            {
                "recipe_id": 0 if (l_i in moe_dense_layers) else 1,
                "rope_profile_id": 0,
                "kv_src_layer": 0xFFFF,
                "head_dim": 0,
                "num_kv_heads": 0,
                "swa_window": QMX_SWA_INHERIT,
                "layer_flags": 0,
            }
            for l_i in range(n_layers)
        ]
    return config, specs


def load_karpathy_bin(bin_path: str, tok_path: str = None):
    with open(bin_path, "rb") as f:
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("<7i", f.read(28))
        shared_classifier = vocab_size > 0
        vocab_size = abs(vocab_size)
        kv_dim = (dim * n_kv_heads) // n_heads

        def read_mat(r, c):
            return np.frombuffer(f.read(r * c * 4), dtype=np.float32).reshape(r, c).copy()

        def read_vec(n):
            return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()

        tok_emb = read_mat(vocab_size, dim)
        rms_att = [read_vec(dim) for _ in range(n_layers)]
        wq = [read_mat(dim, dim) for _ in range(n_layers)]
        wk = [read_mat(kv_dim, dim) for _ in range(n_layers)]
        wv = [read_mat(kv_dim, dim) for _ in range(n_layers)]
        wo = [read_mat(dim, dim) for _ in range(n_layers)]
        rms_ffn = [read_vec(dim) for _ in range(n_layers)]
        w1 = [read_mat(hidden_dim, dim) for _ in range(n_layers)]
        w2 = [read_mat(dim, hidden_dim) for _ in range(n_layers)]
        w3 = [read_mat(hidden_dim, dim) for _ in range(n_layers)]
        rms_final = read_vec(dim)
        f.seek(seq_len * (dim // n_heads) * 4, os.SEEK_CUR)
        wcls = tok_emb if shared_classifier else read_mat(vocab_size, dim)

    tok_bytes = None
    if tok_path and os.path.exists(tok_path):
        tok_bytes = build_tokenizer_from_karpathy_bin(tok_path, vocab_size)

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True, QMX_PIN_LATENCY_SENS, tok_emb),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL, rms_final),
    ]
    if not shared_classifier:
        specs.append(("lm_head.weight", TID_LM_HEAD, 0xFFFF, True, QMX_PIN_STREAM_ONLY, wcls))
    for l in range(n_layers):
        specs.extend([
            (f"blk.{l}.attn_norm", TID_ATTN_NORM, l, False, QMX_PIN_CRITICAL, rms_att[l]),
            (f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, wq[l]),
            (f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, wk[l]),
            (f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, wv[l]),
            (f"blk.{l}.attn_wo", TID_ATTN_WO, l, True, QMX_PIN_LATENCY_SENS, wo[l]),
            (f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, rms_ffn[l]),
            (f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, w1[l]),
            (f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, w3[l]),
            (f"blk.{l}.ffn_down", TID_FFN_DOWN, l, True, QMX_PIN_STREAM_ONLY, w2[l]),
        ])

    config = {
        "vocab_size": vocab_size,
        "max_seq_len": min(seq_len, 512),
        "hidden_dim": dim,
        "intermediate_dim": hidden_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": dim // n_heads,
        "rotary_dim": dim // n_heads,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "shared_classifier": shared_classifier,
        "rope_split_half": False,
        "llama3_rope_scale": False,
        "has_qkv_bias": False,
        "has_o_bias": False,
        "has_subnorm": False,
        "has_subnorm_weights": False,
        "activation": "swiglu",
        "is_bitnet": False,
        "arch_name": "llama2c",
        "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def build_dummy_model():
    rng = np.random.default_rng(42)
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 64, 128, 2, 4, 4, 256, 128

    vocab_pieces = [bytes([i]) for i in range(vocab_size)]
    tok_bytes = serialize_qmx_tokenizer(vocab_pieces, [], 1, 2, -1, False)

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32)),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)),
    ]
    for l in range(n_layers):
        specs.extend([
            (f"blk.{l}.attn_norm", TID_ATTN_NORM, l, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_wo", TID_ATTN_WO, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (hidden_dim, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_up", TID_FFN_UP, l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (hidden_dim, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_down", TID_FFN_DOWN, l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (dim, hidden_dim)).astype(np.float32)),
        ])

    config = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "hidden_dim": dim,
        "intermediate_dim": hidden_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": dim // n_heads,
        "rotary_dim": dim // n_heads,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "shared_classifier": True,
        "rope_split_half": False,
        "llama3_rope_scale": False,
        "has_qkv_bias": False,
        "has_o_bias": False,
        "has_subnorm": False,
        "has_subnorm_weights": False,
        "activation": "swiglu",
        "is_bitnet": False,
        "arch_name": "dummy",
        "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def stack_expert_bank(experts: list) -> np.ndarray:
    padded = []
    for e_mat in experts:
        r, c = e_mat.shape
        pr = (TILE_ROWS - (r % TILE_ROWS)) % TILE_ROWS
        if pr > 0:
            e_mat = np.pad(e_mat, ((0, pr), (0, 0)), mode="constant")
        padded.append(e_mat.astype(np.float32, copy=False))
    return np.ascontiguousarray(np.vstack(padded), dtype=np.float32)


def stack_expert_bank_3d(arr3d: np.ndarray) -> np.ndarray:
    assert arr3d.ndim == 3, f"Expected 3D expert tensor, got shape {arr3d.shape}"
    e_cnt, r, c = arr3d.shape
    pr = (TILE_ROWS - (r % TILE_ROWS)) % TILE_ROWS
    if pr > 0:
        arr3d = np.pad(arr3d, ((0, 0), (0, pr), (0, 0)), mode="constant")
    return np.ascontiguousarray(arr3d.astype(np.float32, copy=False).reshape(e_cnt * (r + pr), c))


def build_dummy_moe_model(num_experts: int = 4, top_k: int = 2, with_shared: bool = True):
    rng = np.random.default_rng(2026)
    dim = 64
    exp_inter = 64
    sh_inter = 32 if with_shared else 0
    inter_dim = max(exp_inter, sh_inter)
    n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 2, 4, 4, 256, 128

    vocab_pieces = [bytes([i]) for i in range(vocab_size)]
    tok_bytes = serialize_qmx_tokenizer(vocab_pieces, [], 1, 2, -1, False)

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32)),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)),
    ]
    for l in range(n_layers):
        gate_bank = stack_expert_bank([rng.normal(0, 0.05, (exp_inter, dim)) for _ in range(num_experts)])
        up_bank   = stack_expert_bank([rng.normal(0, 0.05, (exp_inter, dim)) for _ in range(num_experts)])
        down_bank = stack_expert_bank([rng.normal(0, 0.05, (dim, exp_inter)) for _ in range(num_experts)])
        router_w  = rng.normal(0, 0.25, (num_experts, dim)).astype(np.float32)

        specs.extend([
            (f"blk.{l}.attn_norm",  TID_ATTN_NORM,  l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.attn_q",     TID_ATTN_Q,     l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_k",     TID_ATTN_K,     l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_v",     TID_ATTN_V,     l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.attn_wo",    TID_ATTN_WO,    l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_norm",   TID_FFN_NORM,   l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.moe_router", TID_MOE_ROUTER, l, True,  QMX_PIN_CRITICAL,     router_w),
            (f"blk.{l}.moe_gate",   TID_MOE_GATE,   l, True,  QMX_PIN_STREAM_ONLY,  gate_bank),
            (f"blk.{l}.moe_up",     TID_MOE_UP,     l, True,  QMX_PIN_STREAM_ONLY,  up_bank),
            (f"blk.{l}.moe_down",   TID_MOE_DOWN,   l, True,  QMX_PIN_STREAM_ONLY,  down_bank),
        ])
        if with_shared:
            specs.extend([
                (f"blk.{l}.moe_sh_gate", TID_MOE_SH_GATE, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32)),
                (f"blk.{l}.moe_sh_up",   TID_MOE_SH_UP,   l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32)),
                (f"blk.{l}.moe_sh_down", TID_MOE_SH_DOWN, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, sh_inter)).astype(np.float32)),
            ])

    moe_flags = QMX_MOE_FLAG_NORM_TOPK | (QMX_MOE_FLAG_HAS_SHARED if with_shared else 0)
    config = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "hidden_dim": dim,
        "intermediate_dim": inter_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": dim // n_heads,
        "rotary_dim": dim // n_heads,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "shared_classifier": True,
        "rope_split_half": False,
        "llama3_rope_scale": False,
        "has_qkv_bias": False,
        "has_o_bias": False,
        "has_subnorm": False,
        "has_subnorm_weights": False,
        "activation": "swiglu",
        "is_bitnet": False,
        "is_moe": True,
        "moe_num_experts": num_experts,
        "moe_top_k": top_k,
        "moe_expert_inter_dim": exp_inter,
        "moe_shared_inter_dim": sh_inter,
        "moe_first_layer": 0,
        "moe_act_type": QMX_MOE_ACT_SWIGLU,
        "moe_flags": moe_flags,
        "moe_route_scale": 1.0,
        "arch_name": "dummy_moe",
        "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def build_dummy_gemma4_model():
    rng = np.random.default_rng(42026)
    dim, inter_base, n_layers, n_heads, n_kv = 64, 96, 4, 4, 2
    inter_max = inter_base * 2
    ple_dim, vocab_size, seq_len = 32, 256, 128
    vocab_pieces = [bytes([i]) for i in range(vocab_size)]
    tok_bytes = serialize_qmx_tokenizer(vocab_pieces, [], 1, 2, -1, False)

    rope_profiles = [
        {"theta": 10000.0,   "scale_factor": 1.0, "rotary_dim": 16, "freq_dim": 16, "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_SPLIT_HALF},
        {"theta": 1000000.0, "scale_factor": 1.0, "rotary_dim": 16, "freq_dim": 32, "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_SPLIT_HALF | QMX_ROPE_PROF_PROPORTIONAL},
    ]
    layer_descs = [
        {"recipe_id": 0, "rope_profile_id": 0, "kv_src_layer": 0xFFFF, "head_dim": 16, "num_kv_heads": 2, "swa_window": 4, "layer_flags": 0},
        {"recipe_id": 1, "rope_profile_id": 1, "kv_src_layer": 0xFFFF, "head_dim": 32, "num_kv_heads": 2, "swa_window": 0, "layer_flags": 0},
        {"recipe_id": 2, "rope_profile_id": 0, "kv_src_layer": 0,      "head_dim": 16, "num_kv_heads": 2, "swa_window": 4, "layer_flags": 0},
        {"recipe_id": 2, "rope_profile_id": 1, "kv_src_layer": 1,      "head_dim": 32, "num_kv_heads": 2, "swa_window": 0, "layer_flags": 0},
    ]
    base_rcfg = {
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False,
        "has_qk_norm": True, "has_v_norm": True, "attn_scale_1": True,
        "has_post_norm": True, "use_layernorm": False, "has_norm_bias": False,
        "activation": "geglu", "rope_split_half": True,
        "has_ple": True, "has_layer_scale": True,
    }
    rec0 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=False, k_eq_v=False))
    rec1 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=False, k_eq_v=True))
    rec2 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=True,  k_eq_v=False))

    ple_total = n_layers * ple_dim
    specs = [
        ("token_emb.weight",     TID_TOKEN_EMB,     0xFFFF, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32)),
        ("rms_final.weight",     TID_RMS_FINAL,     0xFFFF, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
        ("ple_emb.weight",       TID_PLE_EMB,       0xFFFF, True,  QMX_PIN_STREAM_ONLY,  rng.normal(0, 0.05, (vocab_size, ple_total)).astype(np.float32)),
        ("ple_proj.weight",      TID_PLE_PROJ,      0xFFFF, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (ple_total, dim)).astype(np.float32)),
        ("ple_proj_norm.weight", TID_PLE_PROJ_NORM, 0xFFFF, False, QMX_PIN_CRITICAL,     np.ones(ple_dim, dtype=np.float32)),
    ]
    for l, ld in enumerate(layer_descs):
        l_hd = ld["head_dim"]
        l_qd = n_heads * l_hd
        l_kvd = ld["num_kv_heads"] * l_hd
        l_inter = inter_max if ld["kv_src_layer"] != 0xFFFF else inter_base
        specs.extend([
            (f"blk.{l}.attn_norm",      TID_ATTN_NORM,      l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.attn_q",         TID_ATTN_Q,         l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_qd, dim)).astype(np.float32)),
            (f"blk.{l}.attn_q_norm",    TID_ATTN_Q_NORM,    l, False, QMX_PIN_CRITICAL,     np.ones(l_hd, dtype=np.float32)),
        ])
        if ld["kv_src_layer"] == 0xFFFF:
            specs.extend([
                (f"blk.{l}.attn_k",      TID_ATTN_K,      l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_kvd, dim)).astype(np.float32)),
                (f"blk.{l}.attn_k_norm", TID_ATTN_K_NORM, l, False, QMX_PIN_CRITICAL,     np.ones(l_hd, dtype=np.float32)),
            ])
            if ld["recipe_id"] == 0:
                specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_kvd, dim)).astype(np.float32)))
        specs.extend([
            (f"blk.{l}.attn_wo",        TID_ATTN_WO,        l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, l_qd)).astype(np.float32)),
            (f"blk.{l}.attn_post_norm", TID_ATTN_POST_NORM, l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.ffn_norm",       TID_FFN_NORM,       l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.ffn_gate",       TID_FFN_GATE,       l, True,  QMX_PIN_STREAM_ONLY,  rng.normal(0, 0.05, (l_inter, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_up",         TID_FFN_UP,         l, True,  QMX_PIN_STREAM_ONLY,  rng.normal(0, 0.05, (l_inter, dim)).astype(np.float32)),
            (f"blk.{l}.ffn_down",       TID_FFN_DOWN,       l, True,  QMX_PIN_STREAM_ONLY,  rng.normal(0, 0.05, (dim, l_inter)).astype(np.float32)),
            (f"blk.{l}.ffn_post_norm",  TID_FFN_POST_NORM,  l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.ple_inp_gate",   TID_PLE_INP_GATE,   l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (ple_dim, dim)).astype(np.float32)),
            (f"blk.{l}.ple_proj_out",   TID_PLE_PROJ_OUT,   l, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, ple_dim)).astype(np.float32)),
            (f"blk.{l}.ple_post_norm",  TID_PLE_POST_NORM,  l, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
            (f"blk.{l}.layer_scale",    TID_LAYER_SCALE,    l, False, QMX_PIN_CRITICAL,     np.array([0.85], dtype=np.float32)),
        ])

    config = {
        "vocab_size": vocab_size, "max_seq_len": seq_len, "hidden_dim": dim, "intermediate_dim": inter_max,
        "num_layers": n_layers, "num_heads": n_heads, "num_kv_heads": n_kv,
        "head_dim": 16, "rotary_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "emb_scale": math.sqrt(float(dim)), "logit_softcap": 30.0,
        "shared_classifier": True, "rope_split_half": True, "llama3_rope_scale": False,
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False, "has_subnorm_weights": False,
        "activation": "geglu", "is_bitnet": False,
        "has_ple": True, "ple_dim": ple_dim, "ple_vocab_size": vocab_size,
        "ple_tok_scale": math.sqrt(float(ple_dim)),
        "ple_proj_scale": 1.0 / math.sqrt(float(dim)),
        "ple_mix_scale": 1.0 / math.sqrt(2.0),
        "recipes": [rec0, rec1, rec2], "rope_profiles": rope_profiles, "layer_descs": layer_descs,
        "arch_name": "gemma4_dummy", "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def build_dummy_v12_model():
    rng = np.random.default_rng(12026)
    dim, inter_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 64, 128, 3, 4, 2, 256, 128
    num_experts, top_k, exp_inter, sh_inter = 4, 2, 64, 32
    vocab_pieces = [bytes([i]) for i in range(vocab_size)]
    tok_bytes = serialize_qmx_tokenizer(vocab_pieces, [], 1, 2, -1, False)

    rope_profiles = [
        {"theta": 10000.0,   "scale_factor": 1.0, "rotary_dim": 16, "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_INTERLEAVED},
        {"theta": 1000000.0, "scale_factor": 1.0, "rotary_dim": 16, "scale_type": QMX_ROPE_SCALE_NONE, "flags": QMX_ROPE_PROF_SPLIT_HALF},
    ]
    # R0 (L0): Dense KV donor; R1 (L1): Q-only Shared-KV reader (0 K/V weights); R2 (L2): Global Attn + Sparse MoE
    layer_descs = [
        {"recipe_id": 0, "rope_profile_id": 0, "kv_src_layer": 0xFFFF, "head_dim": 16, "num_kv_heads": 2, "swa_window": 4, "layer_flags": 0},
        {"recipe_id": 1, "rope_profile_id": 0, "kv_src_layer": 0,      "head_dim": 16, "num_kv_heads": 2, "swa_window": 4, "layer_flags": 0},
        {"recipe_id": 2, "rope_profile_id": 1, "kv_src_layer": 0xFFFF, "head_dim": 32, "num_kv_heads": 2, "swa_window": 0, "layer_flags": 0},
    ]

    specs = [
        ("token_emb.weight", TID_TOKEN_EMB, 0xFFFF, True,  QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32)),
        ("rms_final.weight", TID_RMS_FINAL, 0xFFFF, False, QMX_PIN_CRITICAL,     np.ones(dim, dtype=np.float32)),
    ]
    for l, ld in enumerate(layer_descs):
        l_hd = ld["head_dim"]
        l_qd = n_heads * l_hd
        l_kvd = ld["num_kv_heads"] * l_hd
        specs.append((f"blk.{l}.attn_norm", TID_ATTN_NORM, l, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)))
        specs.append((f"blk.{l}.attn_q", TID_ATTN_Q, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_qd, dim)).astype(np.float32)))
        if ld["kv_src_layer"] == 0xFFFF:
            specs.append((f"blk.{l}.attn_k", TID_ATTN_K, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_kvd, dim)).astype(np.float32)))
            specs.append((f"blk.{l}.attn_v", TID_ATTN_V, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (l_kvd, dim)).astype(np.float32)))
        specs.append((f"blk.{l}.attn_wo", TID_ATTN_WO, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, l_qd)).astype(np.float32)))
        specs.append((f"blk.{l}.ffn_norm", TID_FFN_NORM, l, False, QMX_PIN_CRITICAL, np.ones(dim, dtype=np.float32)))

        if ld["recipe_id"] == 2:
            gate_bank = stack_expert_bank([rng.normal(0, 0.05, (exp_inter, dim)) for _ in range(num_experts)])
            up_bank   = stack_expert_bank([rng.normal(0, 0.05, (exp_inter, dim)) for _ in range(num_experts)])
            down_bank = stack_expert_bank([rng.normal(0, 0.05, (dim, exp_inter)) for _ in range(num_experts)])
            router_w  = rng.normal(0, 0.25, (num_experts, dim)).astype(np.float32)
            specs.extend([
                (f"blk.{l}.moe_router",  TID_MOE_ROUTER,  l, True, QMX_PIN_CRITICAL,     router_w),
                (f"blk.{l}.moe_gate",    TID_MOE_GATE,    l, True, QMX_PIN_STREAM_ONLY,  gate_bank),
                (f"blk.{l}.moe_up",      TID_MOE_UP,      l, True, QMX_PIN_STREAM_ONLY,  up_bank),
                (f"blk.{l}.moe_down",    TID_MOE_DOWN,    l, True, QMX_PIN_STREAM_ONLY,  down_bank),
                (f"blk.{l}.moe_sh_gate", TID_MOE_SH_GATE, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32)),
                (f"blk.{l}.moe_sh_up",   TID_MOE_SH_UP,   l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32)),
                (f"blk.{l}.moe_sh_down", TID_MOE_SH_DOWN, l, True, QMX_PIN_LATENCY_SENS, rng.normal(0, 0.05, (dim, sh_inter)).astype(np.float32)),
            ])
        else:
            specs.extend([
                (f"blk.{l}.ffn_gate", TID_FFN_GATE, l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (inter_dim, dim)).astype(np.float32)),
                (f"blk.{l}.ffn_up",   TID_FFN_UP,   l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (inter_dim, dim)).astype(np.float32)),
                (f"blk.{l}.ffn_down", TID_FFN_DOWN, l, True, QMX_PIN_STREAM_ONLY, rng.normal(0, 0.05, (dim, inter_dim)).astype(np.float32)),
            ])

    base_rcfg = {
        "has_qkv_bias": False, "has_o_bias": False, "has_subnorm": False,
        "has_qk_norm": False, "has_post_norm": False, "use_layernorm": False,
        "has_norm_bias": False, "activation": "swiglu", "rope_split_half": False,
    }
    rec0 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=False, is_moe=False))
    rec1 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=True,  is_moe=False))
    rec2 = build_layer_recipe(dict(base_rcfg, kv_shared_reader=False, is_moe=True))

    config = {
        "vocab_size": vocab_size,
        "max_seq_len": seq_len,
        "hidden_dim": dim,
        "intermediate_dim": inter_dim,
        "num_layers": n_layers,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": 16,
        "rotary_dim": 16,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "shared_classifier": True,
        "rope_split_half": False,
        "llama3_rope_scale": False,
        "has_qkv_bias": False,
        "has_o_bias": False,
        "has_subnorm": False,
        "has_subnorm_weights": False,
        "activation": "swiglu",
        "is_bitnet": False,
        "is_moe": True,
        "moe_num_experts": num_experts,
        "moe_top_k": top_k,
        "moe_expert_inter_dim": exp_inter,
        "moe_shared_inter_dim": sh_inter,
        "moe_first_layer": 2,
        "moe_act_type": QMX_MOE_ACT_SWIGLU,
        "moe_flags": QMX_MOE_FLAG_NORM_TOPK | QMX_MOE_FLAG_HAS_SHARED,
        "moe_route_scale": 1.0,
        "recipes": [rec0, rec1, rec2],
        "rope_profiles": rope_profiles,
        "layer_descs": layer_descs,
        "arch_name": "dummy_v12_het",
        "tokenizer_bytes": tok_bytes,
    }
    return config, specs


def estimate_param_count(config: dict) -> int:
    dim = config["hidden_dim"]
    inter = config["intermediate_dim"]
    layers = config["num_layers"]
    head_dim = config.get("head_dim", dim // config["num_heads"])
    q_dim = config["num_heads"] * head_dim
    kv_dim = config["num_kv_heads"] * head_dim
    if config.get("is_moe", False):
        ffn_p = 3 * dim * (config["moe_num_experts"] * config["moe_expert_inter_dim"] + config.get("moe_shared_inter_dim", 0))
    else:
        ffn_p = 3 * dim * inter
    per_layer = dim * (2 * q_dim + 2 * kv_dim) + ffn_p
    emb = config["vocab_size"] * dim * (1 if config.get("shared_classifier", True) else 2)
    return emb + layers * per_layer


def estimate_min_ram(config: dict, critical_bytes: int) -> int:
    dim = config["hidden_dim"]
    inter = config["intermediate_dim"]
    layers = config["num_layers"]
    seq = config["max_seq_len"]
    head_dim = config.get("head_dim", dim // config["num_heads"])
    kv_dim = config["num_kv_heads"] * head_dim
    kv_bytes = 2 * layers * seq * kv_dim + 2 * layers * seq * config["num_kv_heads"] * 4
    act_bytes = (6 * dim + 2 * inter + config["vocab_size"]) * 4
    lru_bytes = 64 * dim * 4 + 32768
    return min(critical_bytes + kv_bytes + act_bytes + lru_bytes, 0xFFFFFFFF)


class _ChunkedTensor2D:
    def __init__(self, rows: int, cols: int, iter_fn):
        self.rows = int(rows)
        self.cols = int(cols)
        self.iter_fn = iter_fn


def _qmx_tile_byte_sizes(quant_type: int):
    if quant_type == QMX_QUANT_BINARY_1BIT:
        return 64, 4
    if quant_type == QMX_QUANT_TERNARY_158:
        return 128, 4
    if quant_type == QMX_QUANT_Q4_SYM:
        return 256, 4
    if quant_type == QMX_QUANT_Q8_SYM:
        return 512, 4
    if quant_type == QMX_QUANT_Q4_ROW32:
        return 256, TILE_ROWS * 2
    if quant_type == QMX_QUANT_Q8_ROW32:
        return 512, TILE_ROWS * 2
    raise ValueError(f"Unsupported tiled quant_type: {quant_type}")


def export_qmx(output_path: str, config: dict, tensor_specs, primary_quant: int,
               hybrid_emb_q8: bool, compact_align: bool = None, lm_head_quant: int = None,
               imatrix_map: dict = None):
    if not isinstance(tensor_specs, (list, tuple)):
        tensor_specs = list(tensor_specs)
    expected_count = len(tensor_specs)

    est_params = estimate_param_count(config)
    if compact_align is None:
        compact_align = (est_params < 100000)

    tensor_align = CACHE_ALIGN if compact_align else SECTOR_ALIGN
    payload_align = CACHE_ALIGN if compact_align else PAGE_ALIGN

    flags = QMX_FLAG_TILE_MAJOR
    if config.get("shared_classifier", True):
        flags |= QMX_FLAG_SHARED_CLASSIFIER
    if config.get("rope_split_half", False):
        flags |= QMX_FLAG_ROPE_SPLIT_HALF
    if config.get("llama3_rope_scale", False):
        flags |= QMX_FLAG_LLAMA3_ROPE_SCALE
    if config.get("has_qkv_bias", False) or config.get("has_o_bias", False) or config.get("has_norm_bias", False):
        flags |= QMX_FLAG_HAS_BIAS
    logit_softcap = float(config.get("logit_softcap", 0.0) or 0.0)
    attn_softcap = float(config.get("attn_softcap", 0.0) or 0.0)
    if logit_softcap > 0.0:
        flags |= QMX_FLAG_LOGIT_SOFTCAP
    if attn_softcap > 0.0:
        flags |= QMX_FLAG_ATTN_SOFTCAP
    if compact_align:
        flags |= QMX_FLAG_COMPACT_ALIGN

    recipe_table_entries = None
    if config.get("recipes"):
        all_rb = bytearray()
        recipe_table_entries = []
        cur_start = 0
        for rb, rcnt in config["recipes"]:
            all_rb.extend(rb)
            recipe_table_entries.append((cur_start, rcnt))
            cur_start += rcnt
        recipe_bytes = bytes(all_rb)
        recipe_count = cur_start
    else:
        recipe_bytes, recipe_count = build_layer_recipe(config)
    per_tensor_scale = bool(config.get("is_bitnet", False))
    tok_bytes = config.get("tokenizer_bytes") or b""

    ext_chunks = list(config.get("ext_chunks") or [])
    if recipe_table_entries:
        ext_chunks.insert(0, (QMX_TAG_RECIPE_TABLE, QMX_EXT_FLAG_CRITICAL, pack_recipe_table_tlv(recipe_table_entries)))
    if config.get("rope_profiles"):
        ext_chunks.insert(0, (QMX_TAG_ROPE_PROFILES, QMX_EXT_FLAG_CRITICAL, pack_rope_profiles_tlv(config["rope_profiles"])))
    if config.get("layer_descs"):
        ext_chunks.append((QMX_TAG_LAYER_DESC, QMX_EXT_FLAG_CRITICAL, pack_layer_desc_tlv(config["layer_descs"])))
    if config.get("has_ple", False):
        ext_chunks.append((
            QMX_TAG_PLE_CONFIG,
            QMX_EXT_FLAG_CRITICAL,
            pack_ple_config_tlv(
                ple_dim=config["ple_dim"],
                ple_vocab_size=config.get("ple_vocab_size", config["vocab_size"]),
                tok_scale=config.get("ple_tok_scale", math.sqrt(float(config["ple_dim"]))),
                proj_scale=config.get("ple_proj_scale", 1.0 / math.sqrt(float(config["hidden_dim"]))),
                mix_scale=config.get("ple_mix_scale", 1.0 / math.sqrt(2.0)),
                flags=config.get("ple_flags", 0),
            ),
        ))
    if config.get("is_moe", False):
        ext_chunks.insert(0, (
            QMX_TAG_MOE_CONFIG,
            QMX_EXT_FLAG_CRITICAL,
            pack_moe_config_tlv(
                num_experts=config["moe_num_experts"],
                top_k=config["moe_top_k"],
                expert_inter_dim=config["moe_expert_inter_dim"],
                shared_inter_dim=config.get("moe_shared_inter_dim", 0),
                first_moe_layer=config.get("moe_first_layer", 0),
                act_type=config.get("moe_act_type", QMX_MOE_ACT_SWIGLU),
                flags=config.get("moe_flags", QMX_MOE_FLAG_NORM_TOPK),
                route_scale=config.get("moe_route_scale", 1.0),
            ),
        ))
    if not compact_align:
        arch_name = str(config.get("arch_name") or "unknown")
        ext_chunks.append((QMX_TAG_MODEL_META, 0, pack_model_meta_tlv(arch_name, QMX_PACKER_VER, 0)))
    ext_bytes = build_ext_section(ext_chunks)
    if len(ext_bytes) > 65535 * CACHE_ALIGN:
        raise OverflowError("TLV extension section exceeds .qmx v1.2 4MB limit")

    tensor_dir = bytearray()
    tensor_count = 0
    critical_bytes = 0
    imatrix_hits = 0
    matrix_2d_count = 0

    with _CallbackGuard(config.get("_cleanup")), open(output_path, "w+b") as f:
        # 1. Placeholder header (128 bytes)
        f.write(b"\x00" * 128)

        # 2. Recipe
        recipe_offset = pad_file(f, CACHE_ALIGN)
        f.write(recipe_bytes)

        # 3. Placeholder tensor directory (written at the end)
        tensor_dir_offset = pad_file(f, CACHE_ALIGN)
        f.write(b"\x00" * (expected_count * 64))

        # 3b. TLV Extension Section (v1.2)
        if ext_bytes:
            ext_offset = pad_file(f, CACHE_ALIGN)
            if ext_offset >= (1 << 32):
                raise OverflowError("TLV extension offset exceeds 32-bit header field")
            f.write(ext_bytes)
            ext_blocks = len(ext_bytes) // CACHE_ALIGN
        else:
            ext_offset = 0
            ext_blocks = 0

        # 4. Tokenizer
        tokenizer_size = len(tok_bytes)
        if tokenizer_size > 0:
            tokenizer_offset = pad_file(f, CACHE_ALIGN)
            f.write(tok_bytes)
        else:
            tokenizer_offset = 0

        # 5. Stream payload directly to disk
        payload_offset = pad_file(f, payload_align)

        emb_qtype = QMX_QUANT_Q8_ROW32 if primary_quant in (QMX_QUANT_Q4_ROW32, QMX_QUANT_Q8_ROW32) else QMX_QUANT_Q8_SYM

        for name, tid, layer_idx, is_2d, pin_prio, arr_or_fn in tensor_specs:
            arr = arr_or_fn() if callable(arr_or_fn) else arr_or_fn
            if arr is None:
                raise RuntimeError(f"Missing required tensor: {name}")

            name_raw = name.encode("ascii", errors="ignore")[:31]
            name_padded = name_raw + b"\x00" * (32 - len(name_raw))

            cur_abs = pad_file(f, tensor_align)

            if is_2d and tid != TID_MOE_ROUTER:
                is_chunked = isinstance(arr, _ChunkedTensor2D)
                if is_chunked:
                    orig_rows, orig_cols = arr.rows, arr.cols
                else:
                    assert arr.ndim == 2
                    orig_rows, orig_cols = arr.shape
                if tid == TID_LM_HEAD or (tid == TID_TOKEN_EMB and config.get("shared_classifier", True)):
                    if lm_head_quant is not None:
                        use_qtype = lm_head_quant
                    else:
                        use_qtype = emb_qtype if hybrid_emb_q8 else primary_quant
                elif tid in (TID_TOKEN_EMB, TID_PLE_PROJ, TID_PLE_INP_GATE):
                    use_qtype = emb_qtype if hybrid_emb_q8 else primary_quant
                else:
                    use_qtype = primary_quant
                matrix_2d_count += 1
                imp_vec = resolve_imatrix_vector(imatrix_map, name, orig_cols)
                if imp_vec is not None:
                    imatrix_hits += 1

                if is_chunked:
                    tile_b, sc_b = _qmx_tile_byte_sizes(use_qtype)
                    n_tr = align_up(orig_rows, TILE_ROWS) // TILE_ROWS
                    n_tc = align_up(orig_cols, TILE_COLS) // TILE_COLS
                    total_tiles = n_tr * n_tc
                    scales_total = total_tiles * sc_b
                    data_total = total_tiles * tile_b
                    scales_abs = cur_abs
                    scales_off = scales_abs - payload_offset
                    data_abs = align_up(scales_abs + scales_total, CACHE_ALIGN)
                    data_off = data_abs - payload_offset
                    end_abs = align_up(data_abs + data_total, CACHE_ALIGN)
                    f.seek(end_abs - 1)
                    f.write(b"\x00")
                    s_cur = scales_abs
                    d_cur = data_abs
                    for _, chunk_arr in arr.iter_fn():
                        c_sc, c_da, _, _ = quantize_matrix_tiled(chunk_arr, use_qtype, False, importance=imp_vec)
                        f.seek(s_cur)
                        f.write(c_sc)
                        s_cur += len(c_sc)
                        f.seek(d_cur)
                        f.write(c_da)
                        d_cur += len(c_da)
                        del chunk_arr, c_sc, c_da
                    f.seek(end_abs)
                    data_sz = data_total
                    tile_rows = TILE_ROWS
                else:
                    scales_b, data_b, _, _ = quantize_matrix_tiled(arr, use_qtype, per_tensor_scale, importance=imp_vec)

                    scales_off = cur_abs - payload_offset
                    f.write(scales_b)
                    cur_abs = pad_file(f, CACHE_ALIGN)

                    data_off = cur_abs - payload_offset
                    f.write(data_b)
                    data_sz = len(data_b)
                    pad_file(f, CACHE_ALIGN)
                    tile_rows = TILE_ROWS
                    del scales_b, data_b
            else:
                arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
                if is_2d and arr_f32.ndim == 2:
                    orig_rows, orig_cols = arr_f32.shape
                else:
                    arr_f32 = arr_f32.reshape(-1)
                    orig_rows = 1
                    orig_cols = arr_f32.shape[0]
                use_qtype = QMX_QUANT_FP32
                scales_off = 0
                data_off = cur_abs - payload_offset
                raw_f32 = arr_f32.tobytes()
                f.write(raw_f32)
                data_sz = len(raw_f32)
                pad_file(f, CACHE_ALIGN)
                tile_rows = 1
                del arr_f32, raw_f32

            if pin_prio == QMX_PIN_CRITICAL:
                critical_bytes += align_up(data_sz, CACHE_ALIGN)

            if scales_off >= (1 << 48) or data_off >= (1 << 48) or data_sz >= (1 << 32):
                raise OverflowError(f"Tensor '{name}' exceeds .qmx v1.1 descriptor bounds")

            desc = struct.pack(
                DESC_FMT,
                name_padded,
                tid,
                layer_idx,
                use_qtype,
                pin_prio,
                tile_rows,
                orig_rows,
                orig_cols,
                scales_off & 0xFFFFFFFF,
                data_off & 0xFFFFFFFF,
                data_sz,
                (scales_off >> 32) & 0xFFFF,
                (data_off >> 32) & 0xFFFF,
            )
            tensor_dir.extend(desc)
            tensor_count += 1
            if expected_count >= 100 and (tensor_count % 16 == 0 or tensor_count == expected_count):
                print(f"\r[Pack] {tensor_count}/{expected_count} tensors ({f.tell() / (1024.0 * 1024.0):.1f} MB)...", end="", flush=True)
            del arr
            if tensor_count % 32 == 0:
                gc.collect()
        if expected_count >= 100:
            print()

        file_end = f.tell()
        payload_size = file_end - payload_offset
        assert tensor_count == expected_count

        min_ram = estimate_min_ram(config, critical_bytes)
        head_dim = int(config.get("head_dim", config["hidden_dim"] // config["num_heads"]))
        rotary_dim = int(config.get("rotary_dim", head_dim))
        emb_scale = float(config.get("emb_scale", 1.0))
        rope_scale_type = int(config.get("rope_scale_type", QMX_ROPE_SCALE_LLAMA3 if config.get("llama3_rope_scale") else QMX_ROPE_SCALE_NONE))
        rope_scale_factor = float(config.get("rope_scale_factor", 1.0))
        sliding_window = min(max(int(config.get("sliding_window", 0)), 0), 65535)
        swa_pattern = int(config.get("swa_pattern", 0)) & 0xFF

        f.seek(tensor_dir_offset)
        f.write(tensor_dir)
        f.flush()
        f.seek(128)
        file_crc = 0
        rem_crc = file_end - 128
        while rem_crc > 0:
            blk = f.read(min(rem_crc, 4 * 1024 * 1024))
            if not blk:
                break
            file_crc = zlib.crc32(blk, file_crc) & 0xFFFFFFFF
            rem_crc -= len(blk)

        hdr_zero_crc = struct.pack(
            HEADER_FMT,
            QMX_MAGIC,
            QMX_VERSION_1_2,
            flags,
            0,
            file_crc,
            recipe_offset,
            recipe_count,
            tensor_dir_offset,
            tensor_count,
            tokenizer_offset & 0xFFFFFFFF,
            tokenizer_size,
            payload_offset & 0xFFFFFFFF,
            payload_size & 0xFFFFFFFF,
            config["vocab_size"],
            config["max_seq_len"],
            config["hidden_dim"],
            config["intermediate_dim"],
            config["num_layers"],
            config["num_heads"],
            config["num_kv_heads"],
            primary_quant,
            float(config["rms_norm_eps"]),
            float(config["rope_theta"]),
            min_ram,
            (payload_offset >> 32) & 0xFFFFFFFF,
            (payload_size >> 32) & 0xFFFFFFFF,
            head_dim,
            rotary_dim,
            emb_scale,
            logit_softcap,
            attn_softcap,
            rope_scale_factor,
            rope_scale_type,
            1 if config.get("use_layernorm", False) else 0,
            sliding_window,
            (tokenizer_offset >> 32) & 0xFFFFFFFF,
            swa_pattern,
            0,
            ext_blocks,
            ext_offset,
        )
        hdr_crc = zlib.crc32(hdr_zero_crc) & 0xFFFFFFFF
        hdr_final = hdr_zero_crc[:8] + struct.pack("<I", hdr_crc) + hdr_zero_crc[12:]

        f.seek(0)
        f.write(hdr_final)

    size_mb = file_end / (1024.0 * 1024.0)
    size_str = f"{size_mb:.2f} MB" if size_mb >= 1.0 else f"{file_end / 1024.0:.1f} KB"
    if imatrix_map:
        print(f"[iMatrix] Applied calibration weights to {imatrix_hits}/{matrix_2d_count} 2D tensors (entries={len(imatrix_map)})")
    ext_note = f" | ext={len(ext_bytes)}B" if ext_bytes else ""
    print(
        f"[OK] Packed {output_path} ({size_str}) | v1.2{ext_note} | "
        f"quant={QUANT_NAMES[primary_quant]} | layers={config['num_layers']} | "
        f"dim={config['hidden_dim']} | head_dim={head_dim} | min_ram={min_ram / 1024.0:.1f} KB"
    )


def inspect_qmx(path: str):
    if not os.path.exists(path):
        sys.exit(f"Error: file not found: {path}")
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr = f.read(128)
        if len(hdr) < 128:
            sys.exit("Error: truncated QMX header")

        unpacked = struct.unpack(HEADER_FMT, hdr)
        (
            magic, version, flags, stored_crc, stored_file_crc,
            recipe_off, recipe_cnt, tdir_off, t_cnt,
            tok_off, tok_sz, pay_off_lo, pay_sz_lo,
            vocab_sz, max_seq, dim, inter_dim,
            n_layers, n_heads, n_kv_heads, p_quant,
            rms_eps, rope_theta, min_ram,
            pay_off_hi, pay_sz_hi, head_dim, rotary_dim,
            emb_scale, logit_softcap, attn_softcap, rope_scale_factor,
            rope_scale_type, _norm_type, sliding_window, tok_off_hi, swa_pattern,
            ext_flags, ext_blocks, ext_offset
        ) = unpacked

        if magic != QMX_MAGIC:
            sys.exit(f"Error: invalid QMX magic 0x{magic:08X}")

        is_v11 = version >= QMX_VERSION_1_1
        is_v12 = version >= QMX_VERSION_1_2
        ext_sz = (ext_blocks * CACHE_ALIGN) if (is_v12 and ext_blocks > 0) else 0
        tok_off_64 = ((tok_off_hi << 32) | tok_off) if is_v11 else tok_off
        pay_off = ((pay_off_hi << 32) | pay_off_lo) if is_v11 else pay_off_lo
        pay_sz = ((pay_sz_hi << 32) | pay_sz_lo) if is_v11 else pay_sz_lo
        eff_head_dim = head_dim if (is_v11 and head_dim > 0) else (dim // n_heads)
        eff_rot_dim = rotary_dim if (is_v11 and rotary_dim > 0) else eff_head_dim

        zeroed = hdr[:8] + b"\x00\x00\x00\x00" + hdr[12:]
        calc_crc = zlib.crc32(zeroed) & 0xFFFFFFFF
        crc_str = f"0x{stored_crc:08X} ({'VALID' if calc_crc == stored_crc else f'MISMATCH expected 0x{calc_crc:08X}'})"

        print(f"=== QMX Cartridge Info: {os.path.basename(path)} ===")
        print(f"  File Size      : {fsize / 1024.0:.1f} KB ({fsize} bytes)")
        print(f"  Format Version : v{version >> 8}.{version & 0xFF}")
        print(f"  Header CRC32   : {crc_str}")
        if stored_file_crc == 0:
            print("  File CRC32     : 0x00000000 (None / Legacy)")
        else:
            cart_end = max(
                128,
                recipe_off + recipe_cnt * 8,
                tdir_off + t_cnt * 64,
                (tok_off_64 + tok_sz) if tok_sz else 0,
                (ext_offset + ext_sz) if ext_sz else 0,
                pay_off + pay_sz,
            )
            f.seek(128)
            calc_fcrc = 0
            rem_fc = max(0, min(cart_end, fsize) - 128)
            while rem_fc > 0:
                blk = f.read(min(rem_fc, 4 * 1024 * 1024))
                if not blk:
                    break
                calc_fcrc = zlib.crc32(blk, calc_fcrc) & 0xFFFFFFFF
                rem_fc -= len(blk)
            fcrc_ok = (cart_end <= fsize) and (calc_fcrc == stored_file_crc)
            fcrc_str = f"0x{stored_file_crc:08X} ({'VALID' if fcrc_ok else f'MISMATCH expected 0x{calc_fcrc:08X}'})"
            print(f"  File CRC32     : {fcrc_str}")
        print(f"  Primary Quant  : 0x{p_quant:02X} ({QUANT_NAMES.get(p_quant, 'Unknown')})")
        print(f"  Topology       : dim={dim}, inter={inter_dim}, layers={n_layers}, heads={n_heads}/{n_kv_heads}, head_dim={eff_head_dim}, rot_dim={eff_rot_dim}")
        swa_str = f"{sliding_window} (every {swa_pattern}th global)" if (sliding_window and swa_pattern >= 2) else str(sliding_window)
        print(f"  Vocab / Ctx    : vocab={vocab_sz}, max_seq={max_seq}, swa={swa_str}")
        print(f"  RoPE / Norm    : theta={rope_theta:.1f}, scale_type={rope_scale_type} (x{rope_scale_factor:.2f}), eps={rms_eps:.1e}")
        if is_v11:
            print(f"  Scaling / Cap  : emb_scale={emb_scale:.4f}, logit_cap={logit_softcap:.1f}, attn_cap={attn_softcap:.1f}")
        print(f"  Min Stream RAM : {min_ram / 1024.0:.1f} KB")
        print(f"  Flags          : 0x{flags:04X}")
        print(f"  Tokenizer      : {'Embedded (' + str(tok_sz) + ' B @ 0x' + hex(tok_off_64)[2:] + ')' if tok_sz else 'None'}")
        print(f"  Payload Offset : 0x{pay_off:08X} ({pay_sz / 1024.0:.1f} KB, page_aligned={pay_off % 4096 == 0})")

        if is_v12 and ext_sz > 0 and ext_offset + ext_sz <= fsize:
            print(f"  Extensions     : TLV ({ext_sz} B / {ext_blocks} blk @ 0x{ext_offset:X}, flags=0x{ext_flags:02X})")
            f.seek(ext_offset)
            ext_raw = f.read(ext_sz)
            epos = 0
            while epos + 8 <= len(ext_raw):
                ctag, cflg, csz = struct.unpack_from(EXT_CHUNK_FMT, ext_raw, epos)
                if ctag == QMX_TAG_END:
                    break
                epos += 8
                if epos + csz > len(ext_raw):
                    print(f"    [WARN] truncated TLV chunk tag=0x{ctag:04X} size={csz}")
                    break
                cval = ext_raw[epos : epos + csz]
                tlabel = EXT_TAG_NAMES.get(ctag, f"TAG_0x{ctag:04X}")
                crit = "CRITICAL" if (cflg & QMX_EXT_FLAG_CRITICAL) else "optional"
                detail = ""
                if ctag == QMX_TAG_MODEL_META and csz >= 64:
                    an, pv, chint, _ = struct.unpack_from(EXT_META_FMT, cval, 0)
                    an_s = an.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                    pv_s = pv.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                    detail = f" -> arch='{an_s}', packer='{pv_s}', chat_hint={chint}"
                elif ctag == QMX_TAG_MOE_CONFIG and csz >= 32:
                    ne, tk, ei, si, fl, at, mf, rs, _ = struct.unpack_from(EXT_MOE_FMT, cval, 0)
                    detail = f" -> experts={ne}, top_k={tk}, exp_inter={ei}, sh_inter={si}, first_L={fl}, act={at}, flags=0x{mf:02X}, scale={rs:.2f}"
                elif ctag == QMX_TAG_ROPE_PROFILES and csz >= 16:
                    cnt = csz // 16
                    parts = []
                    for ri in range(cnt):
                        th, sf, rd, st, flg, fd, _ = struct.unpack_from(EXT_ROPE_FMT, cval, ri * 16)
                        parts.append(f"P{ri}(theta={th:.0f},rot={rd}/{fd or rd},flg=0x{flg:02X})")
                    detail = " -> " + ", ".join(parts)
                elif ctag == QMX_TAG_PLE_CONFIG and csz >= 32:
                    pd, pv, ts, ps, ms, pf, _ = struct.unpack_from(EXT_PLE_FMT, cval, 0)
                    detail = f" -> ple_dim={pd}, ple_vocab={pv}, scales=({ts:.2f},{ps:.3f},{ms:.3f})"
                elif ctag == QMX_TAG_RECIPE_TABLE and csz >= 8:
                    cnt = csz // 8
                    rparts = []
                    for ri in range(cnt):
                        rs, rc, _ = struct.unpack_from(EXT_RECIPE_FMT, cval, ri * 8)
                        rparts.append(f"R{ri}[{rs}..{rs + rc - 1}]({rc})")
                    detail = " -> " + ", ".join(rparts)
                elif ctag == QMX_TAG_LAYER_DESC and csz >= 16:
                    cnt = csz // 16
                    sh_cnt = 0
                    for li in range(cnt):
                        _, _, ksrc, _, _, _, _ = struct.unpack_from(EXT_LDESC_FMT, cval, li * 16)
                        if ksrc != 0xFFFF:
                            sh_cnt += 1
                    detail = f" -> {cnt} layers ({sh_cnt} shared-KV)"
                print(f"    - {tlabel} ({crit}, {csz} B){detail}")
                epos += align_up(csz, 8)

        f.seek(recipe_off)
        print(f"\n  Layer Recipe VM ({recipe_cnt} instructions):")
        for idx in range(recipe_cnt):
            op, flg, tid, src, dst = struct.unpack("<BBHHH", f.read(8))
            print(f"    {idx:02d}: {OPCODE_NAMES.get(op, f'OP_{op:02X}'):13s} flags=0x{flg:02X} tid=0x{tid:04X} buf[{src}] -> buf[{dst}]")

        f.seek(tdir_off)
        print(f"\n  Tensor Directory ({t_cnt} tensors, showing first 12):")
        for idx in range(min(t_cnt, 12)):
            raw_d = f.read(64)
            tname, tid, lidx, qt, prio, trows, rows, cols, soff_lo, doff_lo, dsz, soff_hi, doff_hi = struct.unpack(DESC_FMT, raw_d)
            clean_name = tname.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
            doff = ((doff_hi << 32) | doff_lo) if is_v11 else doff_lo
            print(f"    [{idx:02d}] {clean_name:22s} L={lidx if lidx != 0xFFFF else -1:2d} q=0x{qt:02X} shape={rows}x{cols} tile_r={trows} off=0x{doff:X} data={dsz}B")


def main():
    parser = argparse.ArgumentParser(description="QMX Forge v1.5.0: Package & Inspect .qmx v1.2 Cartridges")
    parser.add_argument("--info", type=str, help="Inspect an existing .qmx cartridge")
    parser.add_argument("--hf", type=str, help="HuggingFace repo ID or local model directory")
    parser.add_argument("--gguf", type=str, help="Direct import from GGUF v2/v3 file (F32/F16/BF16/Q8_0/Q4_0/Q4_1)")
    parser.add_argument("--input", "-i", type=str, help="Karpathy llama2.c .bin checkpoint")
    parser.add_argument("--tokenizer", "-z", type=str, help="External tokenizer.bin (for Karpathy .bin)")
    parser.add_argument("--dummy", action="store_true", help="Generate synthetic micro-model for testing")
    parser.add_argument("--dummy-moe", action="store_true", help="Generate synthetic 4-expert Sparse MoE micro-model for testing")
    parser.add_argument("--dummy-v12", action="store_true", help="Generate synthetic heterogeneous v1.2 (Dual RoPE + Shared KV) micro-model")
    parser.add_argument("--dummy-gemma4", action="store_true", help="Generate synthetic Gemma 4 E2B/E4B (p-RoPE, k_eq_v, v_norm, Shared KV, Double-Wide MLP, PLE) micro-model")
    parser.add_argument("--output", "-o", type=str, help="Output .qmx file path")
    parser.add_argument("--quant", "-q", choices=["binary", "ternary", "q4", "q8", "q4_r32", "q8_r32"], default="q4")
    parser.add_argument("--max-seq", type=int, default=0, help="Override max_seq_len stored in cartridge header")
    parser.add_argument("--compact", action="store_true", help="Force compact 64B alignment (best for 15K-500K MCU models)")
    parser.add_argument("--no-compact", action="store_true", help="Force 512B/4096B page alignment (best for mmap)")
    parser.add_argument("--no-hybrid-emb", action="store_true", help="Quantize embeddings and lm_head with primary quant instead of Q8")
    parser.add_argument("--lm-head-quant", choices=["auto", "binary", "ternary", "q4", "q8", "q4_r32", "q8_r32"], default="auto", help="Override quantization profile for lm_head (and tied token_emb)")
    parser.add_argument("--imatrix", type=str, help="Calibration importance matrix (.json, .dat, .npz, or .txt)")
    args = parser.parse_args()

    if args.info:
        inspect_qmx(args.info)
        return

    if not args.output:
        sys.exit("Error: specify --output <model.qmx> or --info <model.qmx>")

    q_map = {
        "binary": QMX_QUANT_BINARY_1BIT,
        "ternary": QMX_QUANT_TERNARY_158,
        "q4": QMX_QUANT_Q4_SYM,
        "q8": QMX_QUANT_Q8_SYM,
        "q4_r32": QMX_QUANT_Q4_ROW32,
        "q8_r32": QMX_QUANT_Q8_ROW32,
    }
    p_quant = q_map[args.quant]

    compact = True if args.compact else (False if args.no_compact else None)

    if args.dummy:
        cfg, t_specs = build_dummy_model()
        hybrid = False
        if compact is None:
            compact = False
    elif args.dummy_moe:
        cfg, t_specs = build_dummy_moe_model()
        hybrid = False
        if compact is None:
            compact = False
    elif args.dummy_v12:
        cfg, t_specs = build_dummy_v12_model()
        hybrid = False
        if compact is None:
            compact = False
    elif args.dummy_gemma4:
        cfg, t_specs = build_dummy_gemma4_model()
        hybrid = False
        if compact is None:
            compact = False
    elif args.hf:
        cfg, t_specs = load_hf_safetensors(args.hf, args.max_seq)
        hybrid = not args.no_hybrid_emb
    elif args.gguf:
        cfg, t_specs = load_gguf(args.gguf, args.max_seq)
        hybrid = not args.no_hybrid_emb
    elif args.input:
        cfg, t_specs = load_karpathy_bin(args.input, args.tokenizer)
        hybrid = not args.no_hybrid_emb
    else:
        sys.exit("Error: specify --hf <repo_or_dir>, --gguf <model.gguf>, --input <file.bin>, --dummy, or --info <file.qmx>")

    imatrix_map = load_imatrix(args.imatrix) if args.imatrix else None
    lm_q = None if args.lm_head_quant == "auto" else q_map[args.lm_head_quant]
    export_qmx(args.output, cfg, t_specs, p_quant, hybrid, compact_align=compact, lm_head_quant=lm_q, imatrix_map=imatrix_map)


if __name__ == "__main__":
    main()