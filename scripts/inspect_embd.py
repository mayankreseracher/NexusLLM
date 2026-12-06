import os
import gguf

model_path = os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf")
reader = gguf.GGUFReader(model_path)

for t in reader.tensors:
    if t.name in ["token_embd.weight", "output.weight"]:
        print(f"Tensor: {t.name}")
        print(f"  type: {t.tensor_type} ({t.tensor_type.name if hasattr(t.tensor_type, 'name') else ''})")
        print(f"  shape: {t.shape}")
        print(f"  n_bytes: {t.n_bytes}")
        print(f"  data_offset: {t.data_offset}")
        print(f"  data.shape: {t.data.shape}, dtype: {t.data.dtype}")
