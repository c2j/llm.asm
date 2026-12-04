#!/usr/bin/env python3
"""
Export a LlamaForCausalLM (SmolLM2-135M) safetensors into a compact .mload
binary for the ppc64 inference engine.

Weight format: per-row Q8_0 blocks:
  Each row of K elements -> [K int8][K/32 * 2B fp16 scales], K multiple of 32.
  Row stride = align(K + K/16, 32) bytes.
1D tensors (norms) stored as fp32.
"""
import argparse, json, os, struct, time
import numpy as np

MAGIC = b"PS3M"
VERSION = 1
HEADER_SIZE = 256
TENSOR_NAME_LEN = 48
# dir entry: u32 id | u64 offset | u32 rows | u32 cols | u32 type | u32 stride | char name[48] = 76 -> pad 80
TENSOR_HDR_SIZE = 80

Q8 = 1
F32 = 2
F16 = 3


def align(n, a):
    return (n + a - 1) // a * a


def quantize_q8_rows(w_f32: np.ndarray):
    """w_f32: [out, in] C-order float32 -> (bytes blob, row stride).
    Vectorized: blocks of 32 along axis 1."""
    out_f, in_f = w_f32.shape
    assert in_f % 32 == 0, f"in_features {in_f} not multiple of 32"
    nblocks = in_f // 32
    blocks = w_f32.reshape(out_f, nblocks, 32)
    m = np.max(np.abs(blocks), axis=2)                      # [out, nblocks]
    s = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
    scales = s.astype(np.float16)
    q = np.clip(np.round(blocks / s[:, :, None]), -127, 127).astype(np.int8)
    qs = q.reshape(out_f, in_f)
    row_bytes = in_f + nblocks * 2
    stride = align(row_bytes, 32)
    blob = np.zeros((out_f, stride), dtype=np.uint8)
    blob[:, :in_f] = qs.view(np.uint8)
    blob[:, in_f:in_f + nblocks * 2] = scales.view(np.uint8)
    return blob.tobytes(), stride


def load_safetensors(path):
    tensors = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_off = 8 + hlen
        for name, info in header.items():
            if name == "__metadata__":
                continue
            b0, b1 = info["data_offsets"]
            shape = info["shape"]
            dtype = info["dtype"]
            f.seek(data_off + b0)
            raw = f.read(b1 - b0)
            if dtype == "BF16":
                arr = ((np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                        << 16).view(np.float32)).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(
                    np.float32).reshape(shape)
            else:
                raise ValueError(f"unsupported dtype {dtype} for {name}")
            tensors[name] = np.ascontiguousarray(arr, dtype=np.float32)
    return tensors


def tensor_bytes(w, typ):
    if typ == Q8:
        return quantize_q8_rows(w)
    if typ == F32:
        return w.astype(np.float32).tobytes(), w.shape[1] * 4
    if typ == F16:
        return w.astype(np.float16).tobytes(), w.shape[1] * 2
    raise ValueError(typ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    H = cfg["hidden_size"]; I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]; NH = cfg["num_attention_heads"]
    NKV = cfg["num_key_value_heads"]; HD = H // NH
    V = cfg["vocab_size"]
    print(f"arch: H={H} I={I} L={L} NH={NH} NKV={NKV} HD={HD} V={V}")

    print("loading safetensors...")
    t0 = time.time()
    tensors = load_safetensors(os.path.join(args.model_dir, "model.safetensors"))
    print(f"  {len(tensors)} tensors in {time.time()-t0:.1f}s")

    plan = [("model.embed_tokens.weight", V, H, Q8)]
    for l in range(L):
        p = f"model.layers.{l}."
        plan += [
            (p + "input_layernorm.weight", H, 1, F32),
            (p + "self_attn.q_proj.weight", NH * HD, H, Q8),
            (p + "self_attn.k_proj.weight", NKV * HD, H, Q8),
            (p + "self_attn.v_proj.weight", NKV * HD, H, Q8),
            (p + "self_attn.o_proj.weight", H, NH * HD, Q8),
            (p + "post_attention_layernorm.weight", H, 1, F32),
            (p + "mlp.gate_proj.weight", I, H, Q8),
            (p + "mlp.up_proj.weight", I, H, Q8),
            (p + "mlp.down_proj.weight", H, I, Q8),
        ]
    plan.append(("model.norm.weight", H, 1, F32))

    n = len(plan)
    dir_size = n * TENSOR_HDR_SIZE
    data_start = HEADER_SIZE + dir_size

    header = bytearray(data_start)
    struct.pack_into("<4sI", header, 0, MAGIC, VERSION)
    struct.pack_into("<8I", header, 8, H, I, L, NH, NKV, HD, V, args.ctx)
    struct.pack_into("<I", header, 40, n)

    body = bytearray()
    for i, (name, rows, cols, typ) in enumerate(plan):
        w = tensors[name]
        assert w.size == rows * cols, f"{name}: {w.shape} != ({rows},{cols})"
        w = w.reshape(rows, cols)
        data, stride = tensor_bytes(w, typ)
        off = data_start + len(body)
        body += data
        e = HEADER_SIZE + i * TENSOR_HDR_SIZE
        nm = name.encode()[:TENSOR_NAME_LEN - 1]
        struct.pack_into("<I Q I I I I", header, e, i, off, rows, cols, typ, stride)
        header[e + 32:e + 32 + len(nm)] = nm
        print(f"  [{i:3d}] {name}: {rows}x{cols} t={typ} stride={stride} @{off}")

    with open(args.out, "wb") as f:
        f.write(header)
        f.write(body)
    sz = os.path.getsize(args.out)
    print(f"\nwrote {args.out}: {sz/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
