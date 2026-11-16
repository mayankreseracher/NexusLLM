# Stage C MoE Architectural Conventions Report

**Model Target**: `Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf`  
**Base Architecture**: `qwen35moe` (`qwen3_5_moe_text` in Hugging Face Transformers)  
**Date**: November 16, 2026  
**Status**: Session 1 Report Only (Pre-Implementation Verification)

---

## 1. Summary of Convention Verdicts

| Item | Topic | Authoritative Convention | Verdict | Primary Source Citation |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **Router Scoring** | Softmax over all 90 expert logits, Top-8 selection, followed by top-8 sum renormalization | **CONFIRMED** | `transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (`Qwen3_5MoeTopKRouter.forward`) |
| **C2** | **Shared Expert Gating** | Output modulation: scalar sigmoid factor $\sigma(x \cdot w_{\text{gate\_inp\_shexp}})$ multiplies the 2048-dim shared expert output | **CONFIRMED** | `transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (`Qwen3_5MoeSparseMoeBlock.forward`) |
| **C3** | **FFN Activation** | Standard SwiGLU: $\text{SiLU}(g) \odot u$ on both routed and shared expert projections | **CONFIRMED** | `transformers/src/transformers/models/qwen3_5_moe/configuration_qwen3_5_moe.py` & `modeling_qwen3_5_moe.py` (`Qwen3_5MoeMLP.forward`) |
| **C4** | **Renorm Denominator** | Strictly $\sum_{j=1}^8 \text{top\_values}_j$ (sum of the 8 selected expert probabilities) | **CONFIRMED** | `transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (`Qwen3_5MoeTopKRouter.forward`) |
| **Census** | **MXFP4 Tensors/Layer** | Exactly **3** MXFP4 tensors per layer (all routed experts). Shared expert is `Q8_0`. | **CONFIRMED** | GGUF Tensor Headers of `Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf` across all 40 layers |

---

## 2. Detailed Technical Findings

### C1. Router Scoring Mechanism
* **Question**: Is routing computed via `softmax + renorm` or `sigmoid scores + weight-by-score(+normalize)`?
* **Verdict**: **CONFIRMED** (`softmax + renorm`).
* **Source**:
  * Hugging Face Transformers: [`transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)
  * Class: `Qwen3_5MoeTopKRouter`, method: `forward(self, hidden_states)`
* **Authoritative Implementation**:
  ```python
  class Qwen3_5MoeTopKRouter(nn.Module):
      def __init__(self, config):
          super().__init__()
          self.top_k = config.num_experts_per_tok      # 8
          self.num_experts = config.num_experts        # 90 (or 256 in base config)
          self.hidden_dim = config.hidden_size         # 2048
          self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

      def forward(self, hidden_states):
          hidden_states = hidden_states.reshape(-1, self.hidden_dim)
          router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
          router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
          router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
          router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
          router_top_value = router_top_value.to(router_logits.dtype)
          router_scores = router_top_value
          return router_logits, router_scores, router_indices
  ```
* **Mathematical Definition**:
  $$\mathbf{z} = \mathbf{x} \cdot W_{\text{gate\_inp}}^T \in \mathbb{R}^{90}$$
  $$\mathbf{p} = \text{softmax}(\mathbf{z}) \in \mathbb{R}^{90}, \quad p_i = \frac{e^{z_i}}{\sum_{m=1}^{90} e^{z_m}}$$
  $$\mathcal{E} = \text{top-}8(\mathbf{p}) = \{e_1, e_2, \dots, e_8\}$$
  $$w_i = \frac{p_{e_i}}{\sum_{j=1}^8 p_{e_j}}$$

* **Gate 1 Scope & Parity Interpretation**:
  * Gate 1 artifacts are fixed-input math parity only; end-to-end routing parity is Stage E scope.
  * In the full end-to-end network, layer 0's MoE receives the output of embedding $\to$ norm $\to$ SSM branch $\to$ post-norm, not the raw token 0 embedding. Thus, the Gate 1 logits and selected expert IDs `[86, 77, 12, ...]` verify the mathematical correctness of our router matmul, softmax, top-k, and normalization against an independent recomputation on the exact same fixed input vector.
  * Token 0's logits on this raw embedding span only ~0.075 total (from $-0.056861$ to $+0.018955$), causing all renormalized top-8 weights to be near-tied at $\approx 0.125$. These specific token 0 artifacts are weakly discriminative (small numerical differences could permute ranking without significantly shifting weights). The routing histogram gate (Gate 4, spanning 6 to 40 selections across 256 diverse unit activations) serves as the primary discriminative evidence for router distribution and balance.


---

### C2. Shared Expert Gating & Shape Interpretation
* **Question**: Is $\sigma(x \cdot w_{\text{gate\_inp\_shexp}})$ applied via input-modulation or output-modulation? What is the shape interpretation?
* **Verdict**: **CONFIRMED** (Output-modulation, scalar gate coefficient).
* **Source**:
  * Hugging Face Transformers: [`transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)
  * Class: `Qwen3_5MoeSparseMoeBlock`, method: `forward(self, hidden_states)`
* **Authoritative Implementation**:
  ```python
  class Qwen3_5MoeSparseMoeBlock(nn.Module):
      def __init__(self, config):
          super().__init__()
          self.gate = Qwen3_5MoeTopKRouter(config)
          self.experts = Qwen3_5MoeExperts(config)
          self.shared_expert = Qwen3_5MoeMLP(config, intermediate_size=config.shared_expert_intermediate_size)
          self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

      def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
          # 1. Compute shared expert output:
          shared_expert_output = self.shared_expert(hidden_states_reshaped)
          
          # 2. Compute routed expert output:
          _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
          expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
          
          # 3. Output-modulation of shared expert:
          shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
          
          # 4. Final accumulation:
          expert_output = expert_output + shared_expert_output
          return expert_output
  ```
* **Shape Interpretation in GGUF**:
  * In GGUF, `blk.{bid}.ffn_gate_inp_shexp.weight` is a 1D tensor of shape `[2048]` with `DataType::F32`.
  * Because `self.shared_expert_gate` has `out_features = 1` and `in_features = 2048`, this is a vector inner product:
    $$s = \sum_{c=0}^{2047} x_c \cdot w_{\text{gate\_inp\_shexp}, c} \in \mathbb{R}$$
    $$\gamma = \sigma(s) = \frac{1}{1 + e^{-s}} \in (0, 1)$$
  * The scalar $\gamma$ scales the full 2048-dimensional output vector $y_{\text{shexp}}$:
    $$y_{\text{shexp\_modulated}} = \gamma \cdot y_{\text{shexp}}$$
  * Gating is applied **strictly at the output** of the shared expert (prior to summing with sparse expert outputs), not as an input mask.

---

### C3. FFN Activation Function
* **Question**: Is the FFN activation $\text{SiLU}(g) \odot u$ or another variant?
* **Verdict**: **CONFIRMED** ($\text{SiLU}(g) \odot u$).
* **Source**:
  * Base Checkpoint Config: `https://huggingface.co/tvall43/Qwen3.6-35B-A3B-Heretic/raw/main/config.json` (`"hidden_act": "silu"`)
  * Hugging Face Transformers: `transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (`Qwen3_5MoeMLP.forward`)
* **Authoritative Implementation**:
  ```python
  class Qwen3_5MoeMLP(nn.Module):
      def __init__(self, config, intermediate_size=None):
          super().__init__()
          self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
          self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
          self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
          self.act_fn = ACT2FN[config.hidden_act] # F.silu

      def forward(self, x):
          return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
  ```
* **Mathematical Definition**:
  For an expert $e \in \{1, \dots, N\}$:
  $$g_e = x \cdot (W_{\text{gate}}^{(e)})^T, \quad u_e = x \cdot (W_{\text{up}}^{(e)})^T \quad \in \mathbb{R}^{512}$$
  $$h_e = \text{SiLU}(g_e) \odot u_e \quad \in \mathbb{R}^{512}, \quad \text{where } \text{SiLU}(z) = \frac{z}{1 + e^{-z}}$$
  $$y_e = h_e \cdot (W_{\text{down}}^{(e)})^T \quad \in \mathbb{R}^{2048}$$
  The identical SwiGLU formula applies to the shared expert ($W_{\text{gate\_shexp}}, W_{\text{up\_shexp}}, W_{\text{down\_shexp}}$).

---

### C4. Renorm Denominator
* **Question**: Does the renormalization denominator sum only the top-$k$ probabilities, or does it include routed scaling / unselected terms?
* **Verdict**: **CONFIRMED** (Sum of top-$k$ probabilities only).
* **Source**:
  * Hugging Face Transformers: `transformers/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (`Qwen3_5MoeTopKRouter.forward`):
    ```python
    router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
    router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    ```
* **Mathematical Definition**:
  $$\text{denominator} = \sum_{j=1}^{k} \text{top\_values}_j = \sum_{j=1}^8 p_{e_j}$$
  $$w_i = \frac{p_{e_i}}{\sum_{j=1}^8 p_{e_j}}$$
  The denominator is strictly over the 8 selected experts. The remaining 82 unselected experts and the shared expert do not participate in this normalization.

---

### Census Verification: MXFP4 Tensors per Layer
* **Question**: Are there 3 or 4 MXFP4 tensors per layer?
* **Verdict**: **CONFIRMED** (EXACTLY 3 MXFP4 tensors per layer).
* **Source**:
  * Full census of all 733 tensors in `Qwen3.6-14B-A3B-FableVibes-MXFP4_MOE.1.gguf`.
* **Census Evidence (Layer 3 Example)**:
  1. `blk.3.ffn_gate_exps.weight` [2048, 512, 90] $\rightarrow$ `DataType::MXFP4` (Type 39)
  2. `blk.3.ffn_up_exps.weight`   [2048, 512, 90] $\rightarrow$ `DataType::MXFP4` (Type 39)
  3. `blk.3.ffn_down_exps.weight` [512, 2048, 90] $\rightarrow$ `DataType::MXFP4` (Type 39)
* **Non-MXFP4 Layer 3 MoE Tensors**:
  * `blk.3.ffn_gate_shexp.weight` [2048, 512] $\rightarrow$ `DataType::Q8_0` (Type 8)
  * `blk.3.ffn_up_shexp.weight`   [2048, 512] $\rightarrow$ `DataType::Q8_0` (Type 8)
  * `blk.3.ffn_down_shexp.weight` [512, 2048] $\rightarrow$ `DataType::Q8_0` (Type 8)
  * `blk.3.ffn_gate_inp.weight`   [2048, 90]   $\rightarrow$ `DataType::F32`  (Type 0)
  * `blk.3.ffn_gate_inp_shexp.weight` [2048]  $\rightarrow$ `DataType::F32`  (Type 0)
  * `blk.3.post_attention_norm.weight` [2048] $\rightarrow$ `DataType::F32`  (Type 0)
* **Summary**:
  * Routed expert tensors are quantized to `MXFP4`.
  * Shared expert tensors are quantized to `Q8_0`.
  * Router and shared-expert gating tensors are preserved in full `F32`.
  * Across all 40 layers: $40 \times 3 = 120$ MXFP4 tensors total.
