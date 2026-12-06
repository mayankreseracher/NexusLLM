import os
import gguf

model_path = os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf")
reader = gguf.GGUFReader(model_path)

for t in reader.tensors:
    if t.name in ["token_embd.weight", "output.weight"]:
        print(f"Tensor: {t.name}")
        print(f"  tensor_type: {t.tensor_type.name} ({int(t.tensor_type)})")
        print(f"  shape: {t.shape}")
        print(f"  data_offset: {t.data_offset} (0x{t.data_offset:x})")
        print(f"  n_bytes: {t.n_bytes} (0x{t.n_bytes:x})")
        # Row 0 offset
        row0_offset = t.data_offset
        # Row 1 offset (2176 bytes per row)
        row1_offset = t.data_offset + 2176
        print(f"  Row 0 byte offset: {row0_offset} (0x{row0_offset:x})")
        print(f"  Row 1 byte offset: {row1_offset} (0x{row1_offset:x})")
