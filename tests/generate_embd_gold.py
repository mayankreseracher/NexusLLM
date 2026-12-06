import os
import gguf
import gguf.quants as quants
import numpy as np

model_path = os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf")
reader = gguf.GGUFReader(model_path)

t_embd = [t for t in reader.tensors if t.name == "token_embd.weight"][0]

os.makedirs("tests/data", exist_ok=True)

# Token 0
row0_raw = t_embd.data[0:1] # shape (1, 2176)
deq0_py = quants.dequantize(row0_raw, t_embd.tensor_type)[0].astype(np.float32)
deq0_py.tofile("tests/data/ref_embd_tok0.bin")

# Token 1
row1_raw = t_embd.data[1:2]
deq1_py = quants.dequantize(row1_raw, t_embd.tensor_type)[0].astype(np.float32)
deq1_py.tofile("tests/data/ref_embd_tok1.bin")

print(f"Generated tests/data/ref_embd_tok0.bin ({os.path.getsize('tests/data/ref_embd_tok0.bin')} bytes)")
print(f"Generated tests/data/ref_embd_tok1.bin ({os.path.getsize('tests/data/ref_embd_tok1.bin')} bytes)")
print(f"Token 0 L2 Norm: {np.linalg.norm(deq0_py):.6f}")
print(f"Token 1 L2 Norm: {np.linalg.norm(deq1_py):.6f}")
