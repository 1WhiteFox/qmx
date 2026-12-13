#!/usr/bin/env python3
import json
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import qmx_pack as pack


def dequantize_tiled(scales_b: bytes, data_b: bytes, rows: int, cols: int, qtype: int) -> np.ndarray:
    pad_r = pack.align_up(rows, pack.TILE_ROWS)
    pad_c = pack.align_up(cols, pack.TILE_COLS)
    n_tr = pad_r // pack.TILE_ROWS
    n_tc = pad_c // pack.TILE_COLS
    num_tiles = n_tr * n_tc

    if qtype in (pack.QMX_QUANT_Q4_ROW32, pack.QMX_QUANT_Q8_ROW32):
        sc = np.frombuffer(scales_b, dtype=np.float16).astype(np.float32).reshape(num_tiles, pack.TILE_ROWS, 1)
    else:
        sc = np.frombuffer(scales_b, dtype=np.float32).reshape(num_tiles, 1, 1)

    raw = np.frombuffer(data_b, dtype=np.uint8)
    if qtype in (pack.QMX_QUANT_Q4_SYM, pack.QMX_QUANT_Q4_ROW32):
        raw = raw.reshape(num_tiles, pack.TILE_ROWS, 16)
        lo = (raw & 0x0F).astype(np.int32) - 8
        hi = ((raw >> 4) & 0x0F).astype(np.int32) - 8
        q = np.empty((num_tiles, pack.TILE_ROWS, pack.TILE_COLS), dtype=np.float32)
        q[:, :, 0::2] = lo
        q[:, :, 1::2] = hi
    elif qtype == pack.QMX_QUANT_TERNARY_158:
        raw = raw.reshape(num_tiles, pack.TILE_ROWS, 8)
        lut = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.float32)
        q = np.empty((num_tiles, pack.TILE_ROWS, pack.TILE_COLS), dtype=np.float32)
        for k in range(4):
            q[:, :, k::4] = lut[(raw >> (2 * k)) & 0x03]
    elif qtype in (pack.QMX_QUANT_Q8_SYM, pack.QMX_QUANT_Q8_ROW32):
        q = raw.view(np.int8).astype(np.float32).reshape(num_tiles, pack.TILE_ROWS, pack.TILE_COLS)
    else:
        raise ValueError(f"Unsupported qtype {qtype}")

    dq = (q * sc).reshape(n_tr, n_tc, pack.TILE_ROWS, pack.TILE_COLS).transpose(0, 2, 1, 3)
    return dq.reshape(pad_r, pad_c)[:rows, :cols]


def test_imatrix_weighted_error_reduction():
    rng = np.random.default_rng(2026)
    rows, cols = 32, 64
    mat = rng.normal(0.0, 0.35, size=(rows, cols)).astype(np.float32)
    imp = np.full(cols, 100.0, dtype=np.float32)
    for c in (0, 32):
        mat[:, c] = rng.choice([-4.5, 4.5], size=rows).astype(np.float32)
        imp[c] = 1e-3

    for qtype, name in (
        (pack.QMX_QUANT_Q4_ROW32, "Q4_ROW32"),
        (pack.QMX_QUANT_Q4_SYM, "Q4_SYM"),
        (pack.QMX_QUANT_TERNARY_158, "TERNARY_158"),
    ):
        sc_u, dat_u, _, _ = pack.quantize_matrix_tiled(mat, qtype, False, importance=None)
        sc_w, dat_w, _, _ = pack.quantize_matrix_tiled(mat, qtype, False, importance=imp)
        dq_u = dequantize_tiled(sc_u, dat_u, rows, cols, qtype)
        dq_w = dequantize_tiled(sc_w, dat_w, rows, cols, qtype)
        err_u = float(np.sum(((mat - dq_u) ** 2) * imp[None, :]))
        err_w = float(np.sum(((mat - dq_w) ** 2) * imp[None, :]))
        assert err_w < err_u * 0.5, f"{name}: imatrix did not reduce weighted error ({err_w:.4f} vs {err_u:.4f})"


def test_imatrix_formats_and_aliases():
    with tempfile.TemporaryDirectory() as td:
        vec = np.linspace(1.0, 64.0, 64, dtype=np.float32)

        jp = os.path.join(td, "im.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({
                "model.layers.0.self_attn.q_proj.weight": vec.tolist(),
                "blk.0.attn_output.weight": {"values": (vec * 4.0).tolist(), "ncall": 4},
                "output.weight": vec.tolist(),
            }, f)
        im_j = pack.load_imatrix(jp)
        r_q = pack.resolve_imatrix_vector(im_j, "blk.0.attn_q", 64)
        r_o = pack.resolve_imatrix_vector(im_j, "blk.0.attn_wo", 64)
        r_h = pack.resolve_imatrix_vector(im_j, "lm_head.weight", 64)
        assert r_q is not None and np.allclose(r_q, vec)
        assert r_o is not None and np.allclose(r_o, vec)
        assert r_h is not None and np.allclose(r_h, vec)
        assert pack.resolve_imatrix_vector(im_j, "blk.0.attn_q", 32) is None

        dp = os.path.join(td, "im.dat")
        name_b = b"blk.0.ffn_down.weight"
        with open(dp, "wb") as f:
            f.write(struct.pack("<i", 1))
            f.write(struct.pack("<i", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<ii", 2, 64))
            f.write((vec * 2.0).tobytes())
        im_d = pack.load_imatrix(dp)
        r_d = pack.resolve_imatrix_vector(im_d, "blk.0.ffn_down", 64)
        assert r_d is not None and np.allclose(r_d, vec)

        npzp = os.path.join(td, "im.npz")
        np.savez(npzp, **{"blk.1.attn_k": vec})
        im_n = pack.load_imatrix(npzp)
        assert np.allclose(pack.resolve_imatrix_vector(im_n, "blk.1.attn_k", 64), vec)

        tp = os.path.join(td, "im.txt")
        with open(tp, "w", encoding="utf-8") as f:
            f.write("blk.1.attn_v: " + " ".join(f"{x:.4f}" for x in vec) + "\n")
        im_t = pack.load_imatrix(tp)
        assert np.allclose(pack.resolve_imatrix_vector(im_t, "blk.1.attn_v", 64), vec, atol=1e-3)

        out_qmx = os.path.join(td, "dummy_im.qmx")
        subprocess.run(
            [sys.executable, "tools/qmx_pack.py", "--dummy", "-q", "q4_r32", "--imatrix", jp, "-o", out_qmx],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if os.path.exists("./qmx"):
            res = subprocess.run(
                ["./qmx", "-m", out_qmx, "-p", "Hello", "-n", "8", "--verify-crc"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert "[CRC] Verified OK" in res.stderr


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, val) -> bytes:
    out = bytearray(_gguf_str(key))
    out.extend(struct.pack("<I", vtype))
    if vtype == pack.GGUF_VAL_STRING:
        out.extend(_gguf_str(val))
    elif vtype == pack.GGUF_VAL_UINT32:
        out.extend(struct.pack("<I", int(val)))
    elif vtype == pack.GGUF_VAL_FLOAT32:
        out.extend(struct.pack("<f", float(val)))
    elif vtype == pack.GGUF_VAL_ARRAY:
        etype, items = val
        out.extend(struct.pack("<IQ", etype, len(items)))
        if etype == pack.GGUF_VAL_STRING:
            for it in items:
                out.extend(_gguf_str(it))
        elif etype == pack.GGUF_VAL_INT32:
            out.extend(np.asarray(items, dtype=np.int32).tobytes())
        elif etype == pack.GGUF_VAL_FLOAT32:
            out.extend(np.asarray(items, dtype=np.float32).tobytes())
        else:
            raise ValueError(f"Unsupported test array etype {etype}")
    else:
        raise ValueError(f"Unsupported test kv type {vtype}")
    return bytes(out)


def _encode_ggml(arr: np.ndarray, ggml_type: int) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if ggml_type == pack.GGML_TYPE_F32:
        return arr.tobytes()
    if ggml_type == pack.GGML_TYPE_F16:
        return arr.astype(np.float16).tobytes()
    if ggml_type == pack.GGML_TYPE_BF16:
        u32 = arr.view(np.uint32)
        return ((u32 >> 16) & 0xFFFF).astype(np.uint16).tobytes()
    flat = arr.reshape(-1, 32)
    if ggml_type == pack.GGML_TYPE_Q8_0:
        max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
        sc = (max_abs / 127.0).astype(np.float16)
        sc_f32 = sc.astype(np.float32)
        inv = np.where(sc_f32 == 0.0, 0.0, 1.0 / sc_f32)
        qs = np.clip(np.round(flat * inv), -127.0, 127.0).astype(np.int8)
        out = np.empty((flat.shape[0], 34), dtype=np.uint8)
        out[:, :2] = sc.view(np.uint8)
        out[:, 2:] = qs.view(np.uint8)
        return out.tobytes()
    if ggml_type == pack.GGML_TYPE_Q4_0:
        max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
        sc = (max_abs / 7.0).astype(np.float16)
        sc_f32 = sc.astype(np.float32)
        inv = np.where(sc_f32 == 0.0, 0.0, 1.0 / sc_f32)
        q = np.clip(np.round(flat * inv), -8.0, 7.0).astype(np.int32) + 8
        lo = q[:, :16].astype(np.uint8)
        hi = q[:, 16:].astype(np.uint8)
        out = np.empty((flat.shape[0], 18), dtype=np.uint8)
        out[:, :2] = sc.view(np.uint8)
        out[:, 2:] = lo | (hi << 4)
        return out.tobytes()
    raise ValueError(f"Unsupported test ggml_type {ggml_type}")


def write_test_gguf(path: str, kvs: list, tensor_list: list, alignment: int = 32):
    blob = bytearray()
    infos = []
    for name, arr, gtype in tensor_list:
        rem = len(blob) % alignment
        if rem:
            blob.extend(b"\x00" * (alignment - rem))
        off = len(blob)
        blob.extend(_encode_ggml(arr, gtype))
        dims = tuple(reversed(arr.shape))
        infos.append((name, dims, gtype, off))

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(infos), len(kvs)))
        for k, vt, val in kvs:
            f.write(_gguf_kv(k, vt, val))
        for name, dims, gtype, off in infos:
            f.write(_gguf_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", gtype, off))
        rem = f.tell() % alignment
        if rem:
            f.write(b"\x00" * (alignment - rem))
        f.write(blob)


def test_gguf_import_all_types_and_e2e():
    rng = np.random.default_rng(777)
    dim, inter, n_layers, n_heads, n_kv, vocab, ctx = 64, 128, 2, 4, 4, 256, 128

    tokens = [f"<0x{i:02X}>" if i < 32 or i >= 127 else chr(i) for i in range(vocab)]
    tokens[0], tokens[1], tokens[2] = "<unk>", "<s>", "</s>"
    tok_types = [1] * vocab
    tok_types[0] = tok_types[1] = tok_types[2] = 3

    kvs = [
        ("general.architecture", pack.GGUF_VAL_STRING, "llama"),
        ("general.alignment", pack.GGUF_VAL_UINT32, 32),
        ("llama.embedding_length", pack.GGUF_VAL_UINT32, dim),
        ("llama.feed_forward_length", pack.GGUF_VAL_UINT32, inter),
        ("llama.block_count", pack.GGUF_VAL_UINT32, n_layers),
        ("llama.attention.head_count", pack.GGUF_VAL_UINT32, n_heads),
        ("llama.attention.head_count_kv", pack.GGUF_VAL_UINT32, n_kv),
        ("llama.context_length", pack.GGUF_VAL_UINT32, ctx),
        ("llama.rope.freq_base", pack.GGUF_VAL_FLOAT32, 10000.0),
        ("llama.attention.layer_norm_rms_epsilon", pack.GGUF_VAL_FLOAT32, 1e-5),
        ("tokenizer.ggml.model", pack.GGUF_VAL_STRING, "llama"),
        ("tokenizer.ggml.tokens", pack.GGUF_VAL_ARRAY, (pack.GGUF_VAL_STRING, tokens)),
        ("tokenizer.ggml.token_type", pack.GGUF_VAL_ARRAY, (pack.GGUF_VAL_INT32, tok_types)),
        ("tokenizer.ggml.bos_token_id", pack.GGUF_VAL_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", pack.GGUF_VAL_UINT32, 2),
    ]

    emb = rng.normal(0.0, 0.05, (vocab, dim)).astype(np.float32)
    rms_f = np.ones(dim, dtype=np.float32)
    tensors = [
        ("token_embd.weight", emb, pack.GGML_TYPE_F16),
        ("output_norm.weight", rms_f, pack.GGML_TYPE_F32),
    ]
    ref_mats = {}
    type_cycle = [pack.GGML_TYPE_F32, pack.GGML_TYPE_F16, pack.GGML_TYPE_BF16, pack.GGML_TYPE_Q8_0, pack.GGML_TYPE_Q4_0]
    t_i = 0
    for l in range(n_layers):
        tensors.append((f"blk.{l}.attn_norm.weight", np.ones(dim, dtype=np.float32), pack.GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_norm.weight", np.ones(dim, dtype=np.float32), pack.GGML_TYPE_F32))
        for role, shp in (
            ("attn_q", (dim, dim)),
            ("attn_k", (dim, dim)),
            ("attn_v", (dim, dim)),
            ("attn_output", (dim, dim)),
            ("ffn_gate", (inter, dim)),
            ("ffn_up", (inter, dim)),
            ("ffn_down", (dim, inter)),
        ):
            m = rng.normal(0.0, 0.05, shp).astype(np.float32)
            gt = type_cycle[t_i % len(type_cycle)]
            t_i += 1
            tname = f"blk.{l}.{role}.weight"
            tensors.append((tname, m, gt))
            ref_mats[tname] = (m, gt)

    with tempfile.TemporaryDirectory() as td:
        gguf_path = os.path.join(td, "micro.gguf")
        write_test_gguf(gguf_path, kvs, tensors)

        g = pack.NativeGGUF(gguf_path)
        for tname, (orig, gt) in ref_mats.items():
            got = g.get_tensor(tname)
            assert got.shape == orig.shape, f"Shape mismatch for {tname}: {got.shape} vs {orig.shape}"
            tol = {
                pack.GGML_TYPE_F32: 1e-6,
                pack.GGML_TYPE_F16: 1e-3,
                pack.GGML_TYPE_BF16: 2e-3,
                pack.GGML_TYPE_Q8_0: 3e-3,
                pack.GGML_TYPE_Q4_0: 3.5e-2,
            }[gt]
            max_err = float(np.max(np.abs(got - orig)))
            assert max_err < tol, f"Dequant error too high for {tname} (type={gt}): {max_err} >= {tol}"

        im_gguf = os.path.join(td, "im.gguf")
        im_vec = np.linspace(1.0, 64.0, dim, dtype=np.float32)
        write_test_gguf(
            im_gguf,
            [("general.architecture", pack.GGUF_VAL_STRING, "imatrix")],
            [
                ("blk.0.attn_q.weight.in_sum2", im_vec * 3.0, pack.GGML_TYPE_F32),
                ("blk.0.attn_q.weight.counts", np.full(dim, 3.0, dtype=np.float32), pack.GGML_TYPE_F32),
            ],
        )
        im_loaded = pack.load_imatrix(im_gguf)
        res_v = pack.resolve_imatrix_vector(im_loaded, "blk.0.attn_q", dim)
        assert res_v is not None and np.allclose(res_v, im_vec, atol=1e-5)

        out_qmx = os.path.join(td, "from_gguf.qmx")
        subprocess.run(
            [sys.executable, "tools/qmx_pack.py", "--gguf", gguf_path, "-q", "q4_r32", "--imatrix", im_gguf, "-o", out_qmx],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if os.path.exists("./qmx"):
            res = subprocess.run(
                ["./qmx", "-m", out_qmx, "-p", "Hello", "-n", "8", "-t", "0.0", "--verify-crc"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert "[CRC] Verified OK" in res.stderr
            assert "step0_checksum=" in res.stderr


def test_safetensors_fd_cleanup():
    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "mini.safetensors")
        arr = np.arange(8, dtype=np.float32).reshape(2, 4)
        raw = arr.tobytes()
        hdr_b = json.dumps({"w": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, len(raw)]}}).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_b)))
            f.write(hdr_b)
            f.write(raw)

        with pack.NativeSafeTensors(st_path) as st:
            got = st.get_tensor("w")
            assert np.allclose(got, arr)
            assert st.fp is not None and not st.fp.closed
        assert st.fp is None
        try:
            st.get_tensor("w")
            raise AssertionError("Expected ValueError on closed NativeSafeTensors")
        except ValueError:
            pass


def test_ggml_kquants_and_iq4_bit_exact():
    rng = np.random.default_rng(1337)
    lut = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    def f16_f32(b2: bytes) -> float:
        return float(np.frombuffer(b2, dtype=np.float16)[0])

    def make_f16(v: float) -> bytes:
        return np.float16(v).tobytes()

    def get_scale_min_k4(j: int, sc: bytes):
        if j < 4:
            return sc[j] & 63, sc[j + 4] & 63
        return (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)

    # 1. Q5_0 (2 blocks = 64 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(-0.5, 0.5))
        qh_b = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        raw += d_b + qh_b + qs_b
        d = f16_f32(d_b)
        qh = struct.unpack("<I", qh_b)[0]
        blk = [0.0] * 32
        for j in range(16):
            xh0 = ((qh >> j) << 4) & 0x10
            xh1 = (qh >> (j + 12)) & 0x10
            blk[j] = (((qs_b[j] & 0x0F) | xh0) - 16) * d
            blk[j + 16] = (((qs_b[j] >> 4) | xh1) - 16) * d
        ref.extend(blk)
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q5_0, (2, 32))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-6), "Q5_0 mismatch"

    # 2. Q5_1 (2 blocks = 64 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(-0.5, 0.5))
        m_b = make_f16(rng.uniform(-0.2, 0.2))
        qh_b = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        raw += d_b + m_b + qh_b + qs_b
        d, m = f16_f32(d_b), f16_f32(m_b)
        qh = struct.unpack("<I", qh_b)[0]
        blk = [0.0] * 32
        for j in range(16):
            xh0 = ((qh >> j) << 4) & 0x10
            xh1 = (qh >> (j + 12)) & 0x10
            blk[j] = ((qs_b[j] & 0x0F) | xh0) * d + m
            blk[j + 16] = ((qs_b[j] >> 4) | xh1) * d + m
        ref.extend(blk)
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q5_1, (2, 32))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-6), "Q5_1 mismatch"

    # 3. Q2_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        sc_b = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        d_b = make_f16(rng.uniform(0.01, 0.2))
        dm_b = make_f16(rng.uniform(0.01, 0.2))
        raw += sc_b + qs_b + d_b + dm_b
        d, dm = f16_f32(d_b), f16_f32(dm_b)
        is_idx = 0
        for n in range(0, 256, 128):
            qoff = (n // 128) * 32
            shift = 0
            for _j in range(4):
                sc = sc_b[is_idx]; is_idx += 1
                dl, ml = d * (sc & 0xF), dm * (sc >> 4)
                for l in range(16):
                    ref.append(dl * ((qs_b[qoff + l] >> shift) & 3) - ml)
                sc = sc_b[is_idx]; is_idx += 1
                dl, ml = d * (sc & 0xF), dm * (sc >> 4)
                for l in range(16):
                    ref.append(dl * ((qs_b[qoff + l + 16] >> shift) & 3) - ml)
                shift += 2
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q2_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "Q2_K mismatch"

    # 4. Q3_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        hm_b = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc_b = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        d_b = make_f16(rng.uniform(0.01, 0.2))
        raw += hm_b + qs_b + sc_b + d_b
        d_all = f16_f32(d_b)
        a0, a1, tmp = struct.unpack("<III", sc_b)
        km1, km2 = 0x03030303, 0x0F0F0F0F
        u2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        u3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        u0 = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        u1 = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        scales = struct.unpack("<16b", struct.pack("<IIII", u0, u1, u2, u3))
        m_bit = 1
        is_idx = 0
        for n in range(0, 256, 128):
            qoff = (n // 128) * 32
            shift = 0
            for _j in range(4):
                dl = d_all * (scales[is_idx] - 32); is_idx += 1
                for l in range(16):
                    ref.append(dl * (((qs_b[qoff + l] >> shift) & 3) - (0 if (hm_b[l] & m_bit) else 4)))
                dl = d_all * (scales[is_idx] - 32); is_idx += 1
                for l in range(16):
                    ref.append(dl * (((qs_b[qoff + l + 16] >> shift) & 3) - (0 if (hm_b[l + 16] & m_bit) else 4)))
                shift += 2
                m_bit <<= 1
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q3_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "Q3_K mismatch"

    # 5. Q4_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(0.01, 0.2))
        dm_b = make_f16(rng.uniform(0.01, 0.2))
        sc_b = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        raw += d_b + dm_b + sc_b + qs_b
        d, dm = f16_f32(d_b), f16_f32(dm_b)
        is_idx = 0
        for j in range(0, 256, 64):
            qoff = (j // 64) * 32
            s1, m1 = get_scale_min_k4(is_idx, sc_b)
            s2, m2 = get_scale_min_k4(is_idx + 1, sc_b)
            d1, mn1 = d * s1, dm * m1
            d2, mn2 = d * s2, dm * m2
            for l in range(32):
                ref.append(d1 * (qs_b[qoff + l] & 0xF) - mn1)
            for l in range(32):
                ref.append(d2 * (qs_b[qoff + l] >> 4) - mn2)
            is_idx += 2
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q4_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "Q4_K mismatch"

    # 6. Q5_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(0.01, 0.2))
        dm_b = make_f16(rng.uniform(0.01, 0.2))
        sc_b = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        qh_b = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        raw += d_b + dm_b + sc_b + qh_b + qs_b
        d, dm = f16_f32(d_b), f16_f32(dm_b)
        is_idx = 0
        u1, u2 = 1, 2
        for j in range(0, 256, 64):
            qoff = (j // 64) * 32
            s1, m1 = get_scale_min_k4(is_idx, sc_b)
            s2, m2 = get_scale_min_k4(is_idx + 1, sc_b)
            d1, mn1 = d * s1, dm * m1
            d2, mn2 = d * s2, dm * m2
            for l in range(32):
                ref.append(d1 * ((qs_b[qoff + l] & 0xF) + (16 if (qh_b[l] & u1) else 0)) - mn1)
            for l in range(32):
                ref.append(d2 * ((qs_b[qoff + l] >> 4) + (16 if (qh_b[l] & u2) else 0)) - mn2)
            is_idx += 2
            u1 <<= 2
            u2 <<= 2
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q5_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "Q5_K mismatch"

    # 7. Q6_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        ql_b = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        qh_b = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc_b = rng.integers(-128, 128, size=16, dtype=np.int8).tobytes()
        d_b = make_f16(rng.uniform(0.01, 0.2))
        raw += ql_b + qh_b + sc_b + d_b
        d = f16_f32(d_b)
        sc = struct.unpack("<16b", sc_b)
        blk = [0.0] * 256
        for n in range(0, 256, 128):
            c = n // 128
            qlo, qho, sco = c * 64, c * 32, c * 8
            for l in range(32):
                is_off = l // 16
                q1 = ((ql_b[qlo + l] & 0xF) | (((qh_b[qho + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql_b[qlo + l + 32] & 0xF) | (((qh_b[qho + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql_b[qlo + l] >> 4) | (((qh_b[qho + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql_b[qlo + l + 32] >> 4) | (((qh_b[qho + l] >> 6) & 3) << 4)) - 32
                blk[n + l + 0] = d * sc[sco + is_off + 0] * q1
                blk[n + l + 32] = d * sc[sco + is_off + 2] * q2
                blk[n + l + 64] = d * sc[sco + is_off + 4] * q3
                blk[n + l + 96] = d * sc[sco + is_off + 6] * q4
        ref.extend(blk)
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q6_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "Q6_K mismatch"

    # 8. Q8_K (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d = float(np.float32(rng.uniform(-0.3, 0.3)))
        qs_arr = rng.integers(-128, 128, size=256, dtype=np.int8)
        bsums = np.zeros(16, dtype=np.int16)
        raw += struct.pack("<f", d) + qs_arr.tobytes() + bsums.tobytes()
        ref.extend((qs_arr.astype(np.float32) * d).tolist())
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_Q8_K, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-6), "Q8_K mismatch"

    # 9. IQ4_NL (2 blocks = 64 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(0.01, 0.2))
        qs_b = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        raw += d_b + qs_b
        d = f16_f32(d_b)
        blk = [0.0] * 32
        for j in range(16):
            blk[j] = d * lut[qs_b[j] & 0xF]
            blk[j + 16] = d * lut[qs_b[j] >> 4]
        ref.extend(blk)
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_IQ4_NL, (2, 32))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "IQ4_NL mismatch"

    # 10. IQ4_XS (2 blocks = 512 elems)
    raw = bytearray()
    ref = []
    for _ in range(2):
        d_b = make_f16(rng.uniform(0.01, 0.2))
        sh = int(rng.integers(0, 65536))
        sl_b = rng.integers(0, 256, size=4, dtype=np.uint8).tobytes()
        qs_b = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        raw += d_b + struct.pack("<H", sh) + sl_b + qs_b
        d = f16_f32(d_b)
        for ib in range(8):
            ls = ((sl_b[ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            qoff = ib * 16
            blk = [0.0] * 32
            for j in range(16):
                blk[j] = dl * lut[qs_b[qoff + j] & 0xF]
                blk[j + 16] = dl * lut[qs_b[qoff + j] >> 4]
            ref.extend(blk)
    got = pack._ggml_dequantize(bytes(raw), pack.GGML_TYPE_IQ4_XS, (2, 256))
    assert np.allclose(got.ravel(), np.array(ref, dtype=np.float32), atol=1e-5), "IQ4_XS mismatch"


def test_moe_gguf_and_hf_import():
    rng = np.random.default_rng(202602)
    dim, inter, exp_inter, sh_inter = 64, 128, 64, 32
    n_layers, n_heads, n_kv, vocab, ctx = 2, 4, 2, 256, 128
    n_exp, top_k = 4, 2
    kv_dim = (dim // n_heads) * n_kv

    # --- 1. Synthetic GGUF MoE (L0 dense + L1 3D-bank MoE + shared expert) ---
    tokens = [f"<0x{i:02X}>" if i < 32 or i >= 127 else chr(i) for i in range(vocab)]
    tokens[0], tokens[1], tokens[2] = "<unk>", "<s>", "</s>"
    tok_types = [1] * vocab
    tok_types[0] = tok_types[1] = tok_types[2] = 3

    kvs = [
        ("general.architecture", pack.GGUF_VAL_STRING, "qwen3moe"),
        ("general.alignment", pack.GGUF_VAL_UINT32, 32),
        ("qwen3moe.embedding_length", pack.GGUF_VAL_UINT32, dim),
        ("qwen3moe.feed_forward_length", pack.GGUF_VAL_UINT32, inter),
        ("qwen3moe.expert_feed_forward_length", pack.GGUF_VAL_UINT32, exp_inter),
        ("qwen3moe.expert_shared_feed_forward_length", pack.GGUF_VAL_UINT32, sh_inter),
        ("qwen3moe.expert_count", pack.GGUF_VAL_UINT32, n_exp),
        ("qwen3moe.expert_used_count", pack.GGUF_VAL_UINT32, top_k),
        ("qwen3moe.leading_dense_block_count", pack.GGUF_VAL_UINT32, 1),
        ("qwen3moe.block_count", pack.GGUF_VAL_UINT32, n_layers),
        ("qwen3moe.attention.head_count", pack.GGUF_VAL_UINT32, n_heads),
        ("qwen3moe.attention.head_count_kv", pack.GGUF_VAL_UINT32, n_kv),
        ("qwen3moe.context_length", pack.GGUF_VAL_UINT32, ctx),
        ("qwen3moe.rope.freq_base", pack.GGUF_VAL_FLOAT32, 1000000.0),
        ("qwen3moe.attention.layer_norm_rms_epsilon", pack.GGUF_VAL_FLOAT32, 1e-6),
        ("tokenizer.ggml.model", pack.GGUF_VAL_STRING, "llama"),
        ("tokenizer.ggml.tokens", pack.GGUF_VAL_ARRAY, (pack.GGUF_VAL_STRING, tokens)),
        ("tokenizer.ggml.token_type", pack.GGUF_VAL_ARRAY, (pack.GGUF_VAL_INT32, tok_types)),
        ("tokenizer.ggml.bos_token_id", pack.GGUF_VAL_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", pack.GGUF_VAL_UINT32, 2),
    ]

    tensors = [
        ("token_embd.weight", rng.normal(0.0, 0.05, (vocab, dim)).astype(np.float32), pack.GGML_TYPE_F16),
        ("output_norm.weight", np.ones(dim, dtype=np.float32), pack.GGML_TYPE_F32),
    ]
    for l in range(n_layers):
        tensors.extend([
            (f"blk.{l}.attn_norm.weight", np.ones(dim, dtype=np.float32), pack.GGML_TYPE_F32),
            (f"blk.{l}.attn_q.weight", rng.normal(0, 0.05, (dim, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            (f"blk.{l}.attn_k.weight", rng.normal(0, 0.05, (kv_dim, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            (f"blk.{l}.attn_v.weight", rng.normal(0, 0.05, (kv_dim, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            (f"blk.{l}.attn_output.weight", rng.normal(0, 0.05, (dim, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            (f"blk.{l}.ffn_norm.weight", np.ones(dim, dtype=np.float32), pack.GGML_TYPE_F32),
        ])
        if l == 0:
            tensors.extend([
                ("blk.0.ffn_gate.weight", rng.normal(0, 0.05, (inter, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
                ("blk.0.ffn_up.weight",   rng.normal(0, 0.05, (inter, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
                ("blk.0.ffn_down.weight", rng.normal(0, 0.05, (dim, inter)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            ])
        else:
            tensors.extend([
                ("blk.1.ffn_gate_inp.weight",   rng.normal(0, 0.25, (n_exp, dim)).astype(np.float32), pack.GGML_TYPE_F32),
                ("blk.1.ffn_gate_exps.weight",  rng.normal(0, 0.05, (n_exp, exp_inter, dim)).astype(np.float32), pack.GGML_TYPE_Q4_0),
                ("blk.1.ffn_up_exps.weight",    rng.normal(0, 0.05, (n_exp, exp_inter, dim)).astype(np.float32), pack.GGML_TYPE_Q4_0),
                ("blk.1.ffn_down_exps.weight",  rng.normal(0, 0.05, (n_exp, dim, exp_inter)).astype(np.float32), pack.GGML_TYPE_Q4_0),
                ("blk.1.ffn_gate_shexp.weight", rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
                ("blk.1.ffn_up_shexp.weight",   rng.normal(0, 0.05, (sh_inter, dim)).astype(np.float32), pack.GGML_TYPE_Q8_0),
                ("blk.1.ffn_down_shexp.weight", rng.normal(0, 0.05, (dim, sh_inter)).astype(np.float32), pack.GGML_TYPE_Q8_0),
            ])

    # --- 2. Synthetic HF SafeTensors MoE (OLMoE-style: full-vector QK-Norm + per-expert tensors) ---
    def write_safetensors(st_path: str, tdic: dict):
        hdr = {}
        blobs = bytearray()
        for k, arr in tdic.items():
            a = np.ascontiguousarray(arr, dtype=np.float32)
            raw = a.tobytes()
            start = len(blobs)
            blobs.extend(raw)
            hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [start, len(blobs)]}
        hb = json.dumps(hdr).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.write(blobs)

    with tempfile.TemporaryDirectory() as td:
        gguf_p = os.path.join(td, "qwen3moe_micro.gguf")
        out_gguf_qmx = os.path.join(td, "qwen3moe_micro.qmx")
        write_test_gguf(gguf_p, kvs, tensors)
        subprocess.run(
            [sys.executable, "tools/qmx_pack.py", "--gguf", gguf_p, "-q", "q4_r32", "-o", out_gguf_qmx],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        hf_dir = os.path.join(td, "olmoe_hf")
        os.makedirs(hf_dir, exist_ok=True)
        with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "model_type": "olmoe",
                "hidden_size": dim,
                "intermediate_size": exp_inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "vocab_size": vocab,
                "max_position_embeddings": ctx,
                "num_experts": n_exp,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": False,
                "tie_word_embeddings": True,
            }, f)
        hf_tensors = {
            "model.embed_tokens.weight": rng.normal(0, 0.05, (vocab, dim)),
            "model.norm.weight": np.ones(dim),
        }
        for l in range(2):
            p = f"model.layers.{l}."
            hf_tensors[f"{p}input_layernorm.weight"] = np.ones(dim)
            hf_tensors[f"{p}self_attn.q_proj.weight"] = rng.normal(0, 0.05, (dim, dim))
            hf_tensors[f"{p}self_attn.k_proj.weight"] = rng.normal(0, 0.05, (kv_dim, dim))
            hf_tensors[f"{p}self_attn.v_proj.weight"] = rng.normal(0, 0.05, (kv_dim, dim))
            hf_tensors[f"{p}self_attn.q_norm.weight"] = np.ones(dim)
            hf_tensors[f"{p}self_attn.k_norm.weight"] = np.ones(kv_dim)
            hf_tensors[f"{p}self_attn.o_proj.weight"] = rng.normal(0, 0.05, (dim, dim))
            hf_tensors[f"{p}post_attention_layernorm.weight"] = np.ones(dim)
            hf_tensors[f"{p}mlp.gate.weight"] = rng.normal(0, 0.25, (n_exp, dim))
            for e in range(n_exp):
                hf_tensors[f"{p}mlp.experts.{e}.gate_proj.weight"] = rng.normal(0, 0.05, (exp_inter, dim))
                hf_tensors[f"{p}mlp.experts.{e}.up_proj.weight"]   = rng.normal(0, 0.05, (exp_inter, dim))
                hf_tensors[f"{p}mlp.experts.{e}.down_proj.weight"] = rng.normal(0, 0.05, (dim, exp_inter))
        write_safetensors(os.path.join(hf_dir, "model.safetensors"), hf_tensors)
        out_hf_qmx = os.path.join(td, "olmoe_micro.qmx")
        subprocess.run(
            [sys.executable, "tools/qmx_pack.py", "--hf", hf_dir, "-q", "q4_r32", "-o", out_hf_qmx],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        if os.path.exists("./qmx"):
            for qp in (out_gguf_qmx, out_hf_qmx):
                r_ram = subprocess.run(
                    ["./qmx", "-m", qp, "-p", "Hello", "-n", "6", "-t", "0.0", "-b", "scalar", "--verify-crc"],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                r_str = subprocess.run(
                    ["./qmx", "-m", qp, "-p", "Hello", "-n", "6", "-t", "0.0", "-b", "scalar", "--stream"],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                assert "[CRC] Verified OK" in r_ram.stderr
                chk1 = r_ram.stderr.split("step0_checksum=")[1].split()[0]
                chk2 = r_str.stderr.split("step0_checksum=")[1].split()[0]
                assert chk1 == chk2, f"MoE RAM vs STREAM checksum mismatch on {qp}: {chk1} vs {chk2}"


def main():
    test_imatrix_weighted_error_reduction()
    test_imatrix_formats_and_aliases()
    test_gguf_import_all_types_and_e2e()
    test_ggml_kquants_and_iq4_bit_exact()
    test_moe_gguf_and_hf_import()
    # Pre-flight fallback check: unsupported IQ2_XXS tensor fails fast with clear hint
    with tempfile.TemporaryDirectory() as td:
        bad_gguf = os.path.join(td, "bad_iq2.gguf")
        def _gstr(text: str) -> bytes:
            b = text.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        with open(bad_gguf, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))
            f.write(_gstr("general.architecture") + struct.pack("<I", pack.GGUF_VAL_STRING) + _gstr("llama"))
            f.write(_gstr("token_embd.weight") + struct.pack("<I2QIQ", 2, 256, 2, 16, 0))
            f.write(b"\x00" * 64)
        try:
            pack.load_gguf(bad_gguf)
            raise AssertionError("Expected RuntimeError for unsupported IQ2_XXS GGUF")
        except RuntimeError as e:
            assert "IQ2_XXS" in str(e) and "Q4_K_M" in str(e), f"Unexpected error message: {e}"
    test_safetensors_fd_cleanup()
    print("[PASS] Packer imatrix + GGUF (F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K..Q8_K/IQ4_NL/IQ4_XS, e2e CRC) tests passed!")


if __name__ == "__main__":
    main()
