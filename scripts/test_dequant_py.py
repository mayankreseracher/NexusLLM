import os
import gguf
import gguf.quants as quants
import numpy as np
import struct

model_path = os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf")
reader = gguf.GGUFReader(model_path)

t_embd = [t for t in reader.tensors if t.name == "token_embd.weight"][0]

# Dequantize token 0 and token 1 using gguf-py
row0_raw = t_embd.data[0:1] # shape (1, 2176)
row1_raw = t_embd.data[1:2]

deq0_py = quants.dequantize(row0_raw, t_embd.tensor_type)[0] # shape (2048,)
deq1_py = quants.dequantize(row1_raw, t_embd.tensor_type)[0]

print("deq0_py shape:", deq0_py.shape, "dtype:", deq0_py.dtype)
print("deq0_py first 10:", deq0_py[:10])
print("deq0_py norm:", np.linalg.norm(deq0_py))

print("deq1_py shape:", deq1_py.shape, "dtype:", deq1_py.dtype)
print("deq1_py first 10:", deq1_py[:10])
print("deq1_py norm:", np.linalg.norm(deq1_py))

# Now let's implement the C++ manual decoding in python exactly as written in test_full_model_real.cpp
def manual_c_decode(raw_row_bytes):
    # 64 blocks of 34 bytes
    out = []
    for b in range(64):
        blk_bytes = raw_row_bytes[b*34 : (b+1)*34]
        # uint16_t d
        d_raw = struct.unpack("<H", blk_bytes[:2])[0]
        # fp16 to fp32 via numpy float16
        d = np.frombuffer(struct.pack("<H", d_raw), dtype=np.float16)[0].astype(np.float32)
        # 32 int8
        qs = struct.unpack("<32b", blk_bytes[2:34])
        for q in qs:
            out.append(float(d * q))
    return np.array(out, dtype=np.float32)

c_row0 = manual_c_decode(row0_raw.tobytes())
c_row1 = manual_c_decode(row1_raw.tobytes())

print("c_row0 first 10:", c_row0[:10])
print("c_row0 norm:", np.linalg.norm(c_row0))

diff0 = np.abs(c_row0 - deq0_py)
print("Row 0: max abs diff:", np.max(diff0), "exact match:", np.sum(c_row0 == deq0_py), "/ 2048")

diff1 = np.abs(c_row1 - deq1_py)
print("Row 1: max abs diff:", np.max(diff1), "exact match:", np.sum(c_row1 == deq1_py), "/ 2048")
