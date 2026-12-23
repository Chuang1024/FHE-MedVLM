#!/usr/bin/env python3
"""Capture Qwen decoder pre-softmax scores for all 64 layers + pre-final-norm hidden + first token."""
import math, types
import numpy as np, torch
from pathlib import Path
from PIL import Image
W = Path("/home/user/medveil_fhe/weights/lingshu-32b")
QUESTION = "Describe the visible colors briefly."
img = Image.open("/home/user/medveil_fhe/runs/lingshu_ref/color_blocks_synthetic.png").convert("RGB")
ref = np.load("/home/user/medveil_fhe/ref32_tokens_raster.npy").astype(np.float32)
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mm
processor = AutoProcessor.from_pretrained(str(W), local_files_only=True, use_fast=False, min_pixels=224*224, max_pixels=224*224)
prompt = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}], tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[img], return_tensors="pt")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(W), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True, attn_implementation="eager").eval()
class DummyVisual(torch.nn.Module):
    def __init__(self, tok): super().__init__(); self.tok = tok; self.dtype = torch.bfloat16
    def forward(self, pixel_values, grid_thw=None, **kw): return torch.from_numpy(self.tok).to(dtype=torch.bfloat16)
scores = {}
def patched_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                    output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None):
    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states); key_states = self.k_proj(hidden_states); value_states = self.v_proj(hidden_states)
    query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = mm.apply_multimodal_rotary_pos_emb(query_states, key_states, cos, sin, self.rope_scaling["mrope_section"])
    key_states = mm.repeat_kv(key_states, self.num_key_value_groups)
    value_states = mm.repeat_kv(value_states, self.num_key_value_groups)
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
    scores[int(self.layer_idx)] = attn_weights.detach().float().cpu().numpy()
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    return self.o_proj(attn_output), None, past_key_value
for b in range(64):
    model.model.layers[b].self_attn.forward = types.MethodType(patched_forward, model.model.layers[b].self_attn)
pre_norm = {}
def norm_hook(mod, inp):
    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
    pre_norm["h"] = x.cpu().numpy()
h = model.model.norm.register_forward_pre_hook(norm_hook)
orig = model.visual; model.visual = DummyVisual(ref)
with torch.no_grad():
    out = model(**inputs)
model.visual = orig; h.remove()
T = 91
rows = np.zeros((64, 40 * T, T), dtype=np.float32)
# flatten order is head-major: row = h*T + q; row_q is q repeated for each head
row_q = np.tile(np.arange(T), 40).astype(np.int64)
for b in range(64):
    s = scores[b][0]  # heads, q, k
    r = s.reshape(40 * T, T).copy()
    for h in range(40):
        for q in range(T):
            r[h * T + q, q + 1:] = 0.0
    rows[b] = r
np.save("/home/user/medveil_fhe/decoder_scores_rows.npy", rows)
np.save("/home/user/medveil_fhe/decoder_score_row_q.npy", row_q)
np.save("/home/user/medveil_fhe/decoder_final_pre_norm_ref.npy", pre_norm["h"])
np.save("/home/user/medveil_fhe/decoder_final_ref.npy", out.logits[0, -1].float().cpu().numpy())
print("scores rows", rows.shape, "pre_norm", pre_norm["h"].shape, "first token", int(out.logits[0, -1].argmax()), flush=True)
