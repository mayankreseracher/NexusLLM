#!/usr/bin/env python3
"""
Generate Gold Reference Data for Phase 6 Stage D Gated DeltaNet (SSM) Layer.
Target: blk.0 of Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf
"""

import os
import sys
import argparse
import numpy as np
import gguf

def parse_args():
    parser = argparse.ArgumentParser(description="Generate SSM Gold Reference Data")
    parser.add_argument("--model", type=str, 
                        default=os.environ.get("NEXUS_MODEL_PATH", "../Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf"),
                        help="Path to GGUF model")
    parser.add_argument("--out-dir", type=str, default="build",
                        help="Output directory for .npy gold files")
    return parser.parse_args()

def l2norm(x, eps=1e-6):
    inv = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x * inv

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Reading tensors from {args.model}...")
    reader = gguf.GGUFReader(args.model)
    
    weights = {}
    target_names = [
        "blk.0.attn_norm.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
    ]
    
    for t in reader.tensors:
        if t.name in target_names:
            if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                weights[t.name] = gguf.quants.dequantize(t.data, t.tensor_type)
            else:
                weights[t.name] = t.data.copy()
                
    for name in target_names:
        assert name in weights, f"Missing required tensor {name}"
        
    print(f"Successfully loaded all {len(weights)} required tensors for blk.0 SSM.")
    
    W_qkv = weights["blk.0.attn_qkv.weight"]       # (8192, 2048)
    W_gate = weights["blk.0.attn_gate.weight"]     # (4096, 2048)
    W_alpha = weights["blk.0.ssm_alpha.weight"]    # (32, 2048)
    W_beta = weights["blk.0.ssm_beta.weight"]      # (32, 2048)
    W_conv = weights["blk.0.ssm_conv1d.weight"]    # (8192, 4)
    ssm_a = weights["blk.0.ssm_a"]                 # (32,)
    ssm_dt_bias = weights["blk.0.ssm_dt.bias"]     # (32,)
    ssm_norm = weights["blk.0.ssm_norm.weight"]    # (128,)
    W_out = weights["blk.0.ssm_out.weight"]        # (2048, 4096)
    
    # -------------------------------------------------------------------------
    # 1. Generate 8 Deterministic Tokens
    # -------------------------------------------------------------------------
    np.random.seed(1337)
    x_seq = (np.random.randn(8, 2048).astype(np.float32) * 0.02).astype(np.float32)
    
    conv_hist = np.zeros((8192, 3), dtype=np.float32)
    S = np.zeros((32, 128, 128), dtype=np.float32)
    
    gold_conv_out = []
    gold_y_out = []
    
    # Also save intermediate per-token data for batch matrix equivalence
    k_all = [] # (8, 32, 128)
    v_all = [] # (8, 32, 128)
    lam_all = [] # (8, 32)
    beta_all = [] # (8, 32)
    
    for t in range(8):
        x_t = x_seq[t]
        
        # Projections
        qkv_raw = W_qkv @ x_t     # (8192,)
        z = W_gate @ x_t          # (4096,)
        a = W_alpha @ x_t         # (32,)
        b = W_beta @ x_t          # (32,)
        
        # Conv1D + SiLU
        conv_val = (W_conv[:, 0] * conv_hist[:, 0] +
                    W_conv[:, 1] * conv_hist[:, 1] +
                    W_conv[:, 2] * conv_hist[:, 2] +
                    W_conv[:, 3] * qkv_raw)
        tilde_x = conv_val / (1.0 + np.exp(-conv_val))
        gold_conv_out.append(tilde_x.copy())
        
        # Shift conv history
        conv_hist[:, 0] = conv_hist[:, 1]
        conv_hist[:, 1] = conv_hist[:, 2]
        conv_hist[:, 2] = qkv_raw
        
        # Slice Q, K, V
        Q = tilde_x[0:2048].reshape(16, 128)
        K = tilde_x[2048:4096].reshape(16, 128)
        V = tilde_x[4096:8192].reshape(32, 128)
        
        # Gating
        g = -np.exp(ssm_a) * np.log1p(np.exp(a + ssm_dt_bias))
        lambda_h = np.exp(g) # (32,)
        beta_h = 1.0 / (1.0 + np.exp(-b)) # (32,)
        
        # L2-norm on Q and K
        Q_hat = l2norm(Q, eps=1e-6) # (16, 128)
        K_hat = l2norm(K, eps=1e-6) # (16, 128)
        
        # Recurrence
        y_norm_heads = []
        k_step = []
        v_step = []
        for h in range(32):
            q_h = Q_hat[h // 2]
            k_h = K_hat[h // 2]
            v_h = V[h]
            
            k_step.append(k_h)
            v_step.append(v_h)
            
            # State decay
            S[h] = lambda_h[h] * S[h]
            
            # Retrieval
            kv_mem = k_h @ S[h]
            
            # Delta correction
            delta = beta_h[h] * (v_h - kv_mem)
            
            # Outer product update
            S[h] = S[h] + np.outer(k_h, delta)
            
            # Query readout
            y_h = q_h @ S[h]
            
            # RMSNorm per head
            rms = np.sqrt(np.mean(y_h * y_h) + 1e-6)
            y_norm = (y_h / rms) * ssm_norm
            y_norm_heads.append(y_norm)
            
        y_cat = np.concatenate(y_norm_heads) # (4096,)
        
        # Output gate
        silu_z = z / (1.0 + np.exp(-z))
        y_gated = y_cat * silu_z # (4096,)
        
        # Down-projection
        out_t = W_out @ y_gated # (2048,)
        gold_y_out.append(out_t)
        
        k_all.append(k_step)
        v_all.append(v_step)
        lam_all.append(lambda_h)
        beta_all.append(beta_h)

    gold_conv_out = np.array(gold_conv_out, dtype=np.float32) # (8, 8192)
    gold_y_out = np.array(gold_y_out, dtype=np.float32)       # (8, 2048)
    gold_final_state = S.copy().astype(np.float32)            # (32, 128, 128)
    
    # -------------------------------------------------------------------------
    # 2. Gate 3: Independent Batch Matrix Computation of Final State
    # S_T = sum_{t=0}^{T-1} ( prod_{tau=t+1}^{T-1} M_tau ) * (beta_t * outer(k_t, v_t))
    # where M_t = lambda_t * (I - beta_t * outer(k_t, k_t))
    # -------------------------------------------------------------------------
    gold_batch_state = np.zeros((32, 128, 128), dtype=np.float32)
    k_all = np.array(k_all, dtype=np.float32)     # (8, 32, 128)
    v_all = np.array(v_all, dtype=np.float32)     # (8, 32, 128)
    lam_all = np.array(lam_all, dtype=np.float32) # (8, 32)
    beta_all = np.array(beta_all, dtype=np.float32) # (8, 32)
    
    for h in range(32):
        # Compute M_t for t in 0..7
        M_list = []
        for t in range(8):
            k_t = k_all[t, h]
            lam_t = lam_all[t, h]
            b_t = beta_all[t, h]
            M_t = lam_t * (np.eye(128, dtype=np.float32) - b_t * np.outer(k_t, k_t))
            M_list.append(M_t)
            
        S_h_batch = np.zeros((128, 128), dtype=np.float32)
        for t in range(8):
            term = beta_all[t, h] * np.outer(k_all[t, h], v_all[t, h])
            curr = term
            for tau in range(t + 1, 8):
                curr = M_list[tau] @ curr
            S_h_batch += curr
        gold_batch_state[h] = S_h_batch
        
    diff_batch = np.max(np.abs(gold_final_state - gold_batch_state))
    print(f"Batch state operator verification diff: {diff_batch:.8e}")
    assert diff_batch < 1e-5, f"Batch matrix calculation mismatch: {diff_batch}"
    
    # -------------------------------------------------------------------------
    # 3. Gate 6: Decay distribution over 256 deterministic activations
    # -------------------------------------------------------------------------
    np.random.seed(42)
    X_256 = (np.random.randn(256, 2048).astype(np.float32) * 0.02).astype(np.float32)
    A_256 = X_256 @ W_alpha.T # (256, 32)
    G_256 = -np.exp(ssm_a) * np.log1p(np.exp(A_256 + ssm_dt_bias))
    Lambdas_256 = np.exp(G_256).astype(np.float32) # (256, 32)
    
    # Save artifacts
    np.save(os.path.join(args.out_dir, "ssm_gold_input.npy"), x_seq)
    np.save(os.path.join(args.out_dir, "ssm_gold_conv_out.npy"), gold_conv_out)
    np.save(os.path.join(args.out_dir, "ssm_gold_y_out.npy"), gold_y_out)
    np.save(os.path.join(args.out_dir, "ssm_gold_final_state.npy"), gold_final_state)
    np.save(os.path.join(args.out_dir, "ssm_gold_batch_state.npy"), gold_batch_state)
    np.save(os.path.join(args.out_dir, "ssm_gold_decay_lambdas.npy"), Lambdas_256)
    
    print("All gold reference files successfully written to:", args.out_dir)

if __name__ == "__main__":
    main()
