"""Deep architectural wrapper, exact 44-logical-layer KV cache, and Loop-Indexed BPD Atlas for Nanbeige4.3-3B.

Key capabilities:
1. Exact 44-logical-layer KV cache (fixes upstream modeling_nanbeige.py physical layer_idx collision in use_cache=True)
   with SDPA acceleration and verified parity against use_cache=False.
2. Exact Loop-Indexed BPD Attribution (Loop 0 vs Loop 1 gradient norms and weight-tying conflict cosine
   cos(G_W^(0), G_W^(1)) across all 154 decoder matrices using the exact O(N^2) Gram identity with <50 MB overhead).
3. Deep Architectural Modifications (exact zero-delta identity at initialization):
   - LoopDecoupledLinear: separate Loop-0 (premise encoding) and Loop-1 (deductive chaining) low-rank adapters,
     optionally bootstrapped from Theta-1B / Theta-200M weight-space singular directions V_theta.
   - InterLoopBridge: learnable residual skip + gated low-rank state bridge across the Loop-0 -> Loop-1 norm boundary.
   - Per-layer Loop-1 residual gates (attn/mlp amplification/damping on the second pass).
   - Anchored frozen-Theta weight shift injection W_0 + alpha * (D_theta(z) - D_theta(z_0)).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


TARGET_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LOGIC_SYSTEM_PROMPT = (
    "You are a concise formal logic solver. Reply in plain text (no markdown, no bolding, no bullet headers) "
    "in at most 6 short lines, then immediately output the final line: FINAL: <answer>"
)


def format_logic_prompt(tokenizer, prompt: str, disable_thinking: bool = True) -> str:
    """Format prompt using Nanbeige4.3's native chat template with clean English system prompt."""
    msgs = [
        {"role": "system", "content": LOGIC_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=not disable_thinking,
            )
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if disable_thinking and "<think>" in txt and "</think>" not in txt:
                txt = txt + "\n</think>\n\n"
            return txt
    return prompt


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, S, D] -> [B, 1, S, D]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, head_dim)
        .reshape(bsz, n_kv * n_rep, slen, head_dim)
    )


class LoopDecoupledLinear(nn.Module):
    """Wraps a frozen nn.Linear with either tied or pass-decoupled (Loop 0 != Loop 1) low-rank adapters.

    Exact zero-delta identity at init (B = 0), supporting optional Theta-bootstrapped A initialization.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        mode: str = "loop_decoupled",  # "loop_decoupled" | "tied"
        num_loops: int = 2,
        theta_basis_v: Optional[torch.Tensor] = None,  # [r, in_features] right singular vectors from Theta
        seed: int = 0,
    ):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scale = alpha / float(rank)
        self.mode = mode
        self.num_loops = num_loops
        self.active_loop = 0
        self.enabled = True
        self.theta_prior_A: Optional[torch.Tensor] = None

        n_slots = 1 if mode == "tied" else num_loops
        dev = base.weight.device
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        g = torch.Generator(device="cpu").manual_seed(seed)

        for s in range(n_slots):
            A = torch.empty((rank, self.in_features), dtype=torch.float32)
            if theta_basis_v is not None and theta_basis_v.shape[1] == self.in_features:
                r_use = min(rank, theta_basis_v.shape[0])
                v_norm = F.normalize(theta_basis_v[:r_use].float().cpu(), dim=-1)
                # Exact Kaiming row L2-norm match (~1/sqrt(3)) while aligning rows with Theta singular basis V_theta!
                A[:r_use] = v_norm * (1.0 / math.sqrt(3.0))
                if r_use < rank:
                    nn.init.kaiming_uniform_(A[r_use:], a=math.sqrt(5), generator=g)
                if s == 0:
                    self.register_buffer("theta_init_A", A.clone().to(dev), persistent=False)
            else:
                nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
            B = torch.zeros((self.out_features, rank), dtype=torch.float32)
            self.lora_A.append(nn.Parameter(A.to(dev)))
            self.lora_B.append(nn.Parameter(B.to(dev)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        slot = 0 if self.mode == "tied" else min(self.active_loop, len(self.lora_A) - 1)
        A = self.lora_A[slot].to(x.dtype)
        B = self.lora_B[slot].to(x.dtype)
        delta = F.linear(F.linear(x, A), B) * self.scale
        return out + delta

    def delta_frob_norm(self, slot: int = 0) -> float:
        with torch.no_grad():
            A = self.lora_A[slot].float()
            B = self.lora_B[slot].float()
            # ||B A||_F = sqrt(tr((B^T B)(A A^T))) in O(r^2 (m+n)) without materializing m x n!
            btb = B.T @ B
            aat = A @ A.T
            val = (btb * aat).sum().clamp_min(0.0).sqrt().item() * self.scale
            return float(val)


class InterLoopBridge(nn.Module):
    """Learnable dark-fiber state bridge across the Loop-0 -> Loop-1 inter-loop norm boundary.

    Exact zero-delta identity at initialization:
        h_next = h_normed + gamma * h_raw + W_up(SiLU(W_down(h_normed)))
    where gamma = 0 and W_up = 0 initially.
    """

    def __init__(self, hidden_size: int, bottleneck: int = 128, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32, device=device))
        self.w_down = nn.Linear(hidden_size, bottleneck, bias=False, device=device, dtype=torch.float32)
        self.w_up = nn.Linear(bottleneck, hidden_size, bias=False, device=device, dtype=torch.float32)
        nn.init.normal_(self.w_down.weight, std=1.0 / math.sqrt(hidden_size))
        nn.init.zeros_(self.w_up.weight)
        self.enabled = True

    def forward(self, h_raw: torch.Tensor, h_normed: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h_normed
        g = self.gamma.to(h_raw.dtype)
        hn_f = h_normed.float()
        bridge = self.w_up(F.silu(self.w_down(hn_f))).to(h_normed.dtype)
        return h_normed + g * h_raw + bridge


class LoopedNanbeigeWrapper(nn.Module):
    """Clean, fast, 44-logical-layer KV-cached wrapper around Nanbeige4.3-3B with deep loop modifications."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.n_phys = int(self.config.num_hidden_layers)
        self.num_loops = int(getattr(self.config, "num_loops", 2))
        self.n_heads = int(self.config.num_attention_heads)
        self.n_kv = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.config.hidden_size // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv
        self.hidden_size = int(self.config.hidden_size)
        self.skip_loop_final_norm = bool(getattr(self.config, "skip_loop_final_norm", False))

        # Precompute exact RoPE inverse frequencies once on device (identical to NanbeigeRotaryEmbedding)
        device = next(base_model.parameters()).device
        inv_freq = 1.0 / (
            float(self.config.rope_theta)
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / float(self.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Optional deep architectural modifications (disabled / None until installed)
        self.bridge: Optional[InterLoopBridge] = None
        self.loop1_attn_gate: Optional[nn.Parameter] = None
        self.loop1_mlp_gate: Optional[nn.Parameter] = None
        self.adapters: Dict[str, LoopDecoupledLinear] = {}
        self.gradient_checkpointing = False

    def freeze_base(self) -> None:
        for p in self.base_model.parameters():
            p.requires_grad_(False)

    def install_deep_modifications(
        self,
        selected_layers: Sequence[int],
        target_projs: Sequence[str] = TARGET_PROJS,
        rank: int = 16,
        alpha: float = 32.0,
        adapter_mode: str = "loop_decoupled",  # "loop_decoupled" | "tied"
        enable_bridge: bool = True,
        bridge_dim: int = 128,
        enable_loop1_gates: bool = True,
        theta_bases: Optional[Dict[str, torch.Tensor]] = None,
        seed: int = 42,
    ) -> List[nn.Parameter]:
        """Install circuit-local adapters, inter-loop dark-fiber bridge, and Loop-1 residual gates."""
        self.freeze_base()
        device = next(self.base_model.parameters()).device
        trainable: List[nn.Parameter] = []
        theta_bases = theta_bases or {}

        for li in selected_layers:
            layer = self.base_model.model.layers[li]
            for pname in target_projs:
                parent = layer.self_attn if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
                orig = getattr(parent, pname)
                if isinstance(orig, LoopDecoupledLinear):
                    orig = orig.base
                full_key = f"model.layers.{li}.{'self_attn' if pname in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{pname}.weight"
                basis_v = theta_bases.get(full_key)
                mod = LoopDecoupledLinear(
                    orig,
                    rank=rank,
                    alpha=alpha,
                    mode=adapter_mode,
                    num_loops=self.num_loops,
                    theta_basis_v=basis_v,
                    seed=seed + li * 31 + TARGET_PROJS.index(pname),
                )
                setattr(parent, pname, mod)
                self.adapters[full_key] = mod
                trainable.extend(list(mod.lora_A.parameters()))
                trainable.extend(list(mod.lora_B.parameters()))

        if enable_bridge:
            self.bridge = InterLoopBridge(self.hidden_size, bottleneck=bridge_dim, device=device)
            trainable.extend(list(self.bridge.parameters()))
        else:
            self.bridge = None

        if enable_loop1_gates:
            self.loop1_attn_gate = nn.Parameter(torch.zeros(self.n_phys, dtype=torch.float32, device=device))
            self.loop1_mlp_gate = nn.Parameter(torch.zeros(self.n_phys, dtype=torch.float32, device=device))
            trainable.extend([self.loop1_attn_gate, self.loop1_mlp_gate])
        else:
            self.loop1_attn_gate = None
            self.loop1_mlp_gate = None

        return trainable

    def uninstall_modifications(self) -> None:
        for li in range(self.n_phys):
            layer = self.base_model.model.layers[li]
            for pname in TARGET_PROJS:
                parent = layer.self_attn if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
                cur = getattr(parent, pname)
                if isinstance(cur, LoopDecoupledLinear):
                    setattr(parent, pname, cur.base)
        self.adapters.clear()
        self.bridge = None
        self.loop1_attn_gate = None
        self.loop1_mlp_gate = None

    def set_mods_enabled(self, on: bool) -> None:
        for mod in self.adapters.values():
            mod.enabled = on
        if self.bridge is not None:
            self.bridge.enabled = on

    def _set_active_loop(self, loop_idx: int) -> None:
        for mod in self.adapters.values():
            mod.active_loop = loop_idx

    def _rope_cos_sin(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S]
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        logical_idx: int,
        loop_idx: int,
        phys_idx: int,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        residual = hidden_states
        h = layer.input_layernorm(hidden_states)

        sa = layer.self_attn
        q = sa.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = sa.k_proj(h).view(bsz, q_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = sa.v_proj(h).view(bsz, q_len, self.n_kv, self.head_dim).transpose(1, 2)

        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            prev = kv_cache[logical_idx]
            if isinstance(prev, list):
                # Preallocated zero-copy static KV buffer: [k_buf, v_buf, cur_len]
                k_buf, v_buf, cur_len = prev
                end_len = cur_len + q_len
                k_buf[:, :, cur_len:end_len, :] = k
                v_buf[:, :, cur_len:end_len, :] = v
                prev[2] = end_len
                k = k_buf[:, :, :end_len, :]
                v = v_buf[:, :, :end_len, :]
            else:
                if prev is not None:
                    k = torch.cat((prev[0], k), dim=2)
                    v = torch.cat((prev[1], v), dim=2)
                kv_cache[logical_idx] = (k, v)

        k_rep = _repeat_kv(k, self.n_rep)
        v_rep = _repeat_kv(v, self.n_rep)

        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False)
        else:
            is_c = q_len > 1 and (kv_cache is None or k_rep.shape[2] == q_len)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=None, is_causal=is_c)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.n_heads * self.head_dim)
        attn_out = sa.o_proj(attn_out)

        if loop_idx == 1 and self.loop1_attn_gate is not None:
            attn_out = attn_out * (1.0 + self.loop1_attn_gate[phys_idx].to(attn_out.dtype))

        hidden_states = residual + attn_out

        residual = hidden_states
        h2 = layer.post_attention_layernorm(hidden_states)
        mlp = layer.mlp
        mlp_out = mlp.down_proj(F.silu(mlp.gate_proj(h2)) * mlp.up_proj(h2))

        if loop_idx == 1 and self.loop1_mlp_gate is not None:
            mlp_out = mlp_out * (1.0 + self.loop1_mlp_gate[phys_idx].to(mlp_out.dtype))

        return residual + mlp_out

    def _build_4d_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        q_len: int,
        kv_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if attention_mask is None and q_len == 1:
            return None
        if attention_mask is None and q_len == kv_len:
            return None
        # attention_mask is [B, kv_len] with 1=valid, 0=pad
        bsz = attention_mask.shape[0]
        # Causal mask: query i (at offset kv_len - q_len + i) attends to key j <= kv_len - q_len + i
        q_pos = torch.arange(kv_len - q_len, kv_len, device=device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
        causal = k_pos <= q_pos  # [q_len, kv_len]
        key_valid = attention_mask[:, :kv_len].bool()[:, None, None, :]  # [B, 1, 1, kv_len]
        allow = causal[None, None, :, :] & key_valid  # [B, 1, q_len, kv_len]
        # Prevent all-masked pad rows from producing NaN in softmax
        all_false = ~allow.any(dim=-1, keepdim=True)
        allow = allow | all_false
        mask = torch.zeros((bsz, 1, q_len, kv_len), dtype=dtype, device=device)
        mask.masked_fill_(~allow, torch.finfo(dtype).min)
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        return_loop_states: bool = False,
        last_token_only: bool = False,
        return_hidden_only: bool = False,
    ):
        bsz, q_len = input_ids.shape
        device = input_ids.device
        past_len = 0
        if kv_cache is not None and kv_cache[0] is not None:
            past_len = int(kv_cache[0][2]) if isinstance(kv_cache[0], list) else kv_cache[0][0].shape[2]
        kv_len = past_len + q_len

        if position_ids is None:
            if attention_mask is not None:
                # Left-padding aware exact position_ids
                pos_all = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                position_ids = pos_all[:, past_len : past_len + q_len]
            else:
                position_ids = torch.arange(past_len, kv_len, device=device).unsqueeze(0).expand(bsz, -1)

        hidden_states = self.base_model.model.embed_tokens(input_ids)
        if self.gradient_checkpointing and self.training and kv_cache is None and not hidden_states.requires_grad:
            hidden_states = hidden_states.detach().requires_grad_(True)
        cos, sin = self._rope_cos_sin(position_ids, hidden_states.dtype)
        attn_mask = self._build_4d_mask(attention_mask, q_len, kv_len, hidden_states.dtype, device)

        loop_outputs = []
        for loop_idx in range(self.num_loops):
            self._set_active_loop(loop_idx)
            for phys_idx, layer in enumerate(self.base_model.model.layers):
                logical_idx = loop_idx * self.n_phys + phys_idx
                if self.gradient_checkpointing and self.training and kv_cache is None:
                    def _fn(h_in, _layer=layer, _lidx=logical_idx, _lp=loop_idx, _pidx=phys_idx):
                        self._set_active_loop(_lp)
                        return self._run_decoder_layer(_layer, h_in, cos, sin, attn_mask, None, _lidx, _lp, _pidx)
                    hidden_states = grad_checkpoint(_fn, hidden_states, use_reentrant=False)
                else:
                    hidden_states = self._run_decoder_layer(
                        layer, hidden_states, cos, sin, attn_mask, kv_cache, logical_idx, loop_idx, phys_idx
                    )

            if not self.skip_loop_final_norm:
                h_raw = hidden_states
                h_normed = self.base_model.model.norm(hidden_states)
                if loop_idx == 0 and self.num_loops > 1 and self.bridge is not None:
                    hidden_states = self.bridge(h_raw, h_normed)
                else:
                    hidden_states = h_normed
            loop_outputs.append(hidden_states)

        if self.skip_loop_final_norm:
            hidden_states = self.base_model.model.norm(hidden_states)
            loop_outputs[-1] = hidden_states

        if return_hidden_only:
            return (hidden_states, loop_outputs) if return_loop_states else hidden_states
        logits = self.base_model.lm_head(hidden_states[:, -1:, :] if last_token_only else hidden_states)
        if return_loop_states:
            return logits, loop_outputs
        return logits

    @torch.inference_mode()
    def generate_batched(
        self,
        tokenizer,
        prompts: Sequence[str],
        max_new_tokens: int = 192,
        batch_size: int = 16,
        use_chat_template: bool = True,
        disable_thinking: bool = True,
        temperature: float = 0.0,
        seed: Optional[int] = None,
    ) -> List[str]:
        """Fast batched greedy or sampled generation using our fixed 44-logical-layer KV cache."""
        was_train = self.training
        self.eval()
        device = next(self.base_model.parameters()).device
        eos_id = int(self.config.eos_token_id)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        formatted: List[str] = [
            format_logic_prompt(tokenizer, p, disable_thinking=disable_thinking) if use_chat_template else p
            for p in prompts
        ]

        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        outputs: List[str] = []
        try:
            for start in range(0, len(formatted), batch_size):
                chunk = formatted[start : start + batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)

                bsz, prompt_len = input_ids.shape
                max_total = prompt_len + max_new_tokens
                dt = self.base_model.model.embed_tokens.weight.dtype
                kv_cache = [
                    [
                        torch.empty((bsz, self.n_kv, max_total, self.head_dim), dtype=dt, device=device),
                        torch.empty((bsz, self.n_kv, max_total, self.head_dim), dtype=dt, device=device),
                        0,
                    ]
                    for _ in range(self.n_phys * self.num_loops)
                ]
                logits = self.forward(input_ids, attention_mask=attn_mask, kv_cache=kv_cache, last_token_only=True)

                def _pick(step_logits: torch.Tensor) -> torch.Tensor:
                    if temperature <= 0.0:
                        return step_logits.argmax(dim=-1, keepdim=True)
                    probs = F.softmax(step_logits.float() / float(temperature), dim=-1)
                    return torch.multinomial(probs, num_samples=1, generator=gen)

                next_tok = _pick(logits[:, -1, :])  # [B, 1]
                finished = next_tok.squeeze(-1) == eos_id
                gen_ids = [next_tok]

                for _step in range(max_new_tokens - 1):
                    if bool(finished.all()):
                        break
                    attn_mask = torch.cat([attn_mask, (~finished).long().unsqueeze(1)], dim=1)
                    step_in = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, pad_id), next_tok)
                    logits = self.forward(step_in, attention_mask=attn_mask, kv_cache=kv_cache, last_token_only=True)
                    next_tok = _pick(logits[:, -1, :])
                    gen_ids.append(torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok))
                    finished = finished | (next_tok.squeeze(-1) == eos_id)

                all_gen = torch.cat(gen_ids, dim=1).cpu().tolist()
                del kv_cache, logits, input_ids, attn_mask, gen_ids
                if torch.cuda.is_available() and torch.cuda.memory_reserved() > 12_500_000_000:
                    torch.cuda.empty_cache()
                for seq in all_gen:
                    if eos_id in seq:
                        seq = seq[: seq.index(eos_id)]
                    outputs.append(tokenizer.decode(seq, skip_special_tokens=True).strip())
        finally:
            tokenizer.padding_side = orig_side
            if was_train:
                self.train()
        return outputs

    def get_linear_module(self, full_key: str) -> nn.Linear:
        """Resolve e.g. 'model.layers.5.mlp.down_proj.weight' -> underlying base nn.Linear."""
        parts = full_key.split(".")
        li = int(parts[2])
        sub = parts[3]
        pname = parts[4]
        layer = self.base_model.model.layers[li]
        parent = layer.self_attn if sub == "self_attn" else layer.mlp
        mod = getattr(parent, pname)
        return mod.base if isinstance(mod, LoopDecoupledLinear) else mod

    def apply_anchored_deltas(self, deltas: Dict[str, torch.Tensor], alpha: float) -> Dict[str, torch.Tensor]:
        """Apply W <- W + alpha * delta in-place and return exact BF16 backup tensors for lossless restore."""
        backups: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key, dW in deltas.items():
                lin = self.get_linear_module(key)
                backups[key] = lin.weight.detach().cpu().clone()
                if alpha != 0.0:
                    w_new = lin.weight.data.float() + float(alpha) * dW.to(lin.weight.device, dtype=torch.float32)
                    lin.weight.data.copy_(w_new.to(lin.weight.dtype))
        return backups

    def restore_weights(self, backups: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for key, orig in backups.items():
                lin = self.get_linear_module(key)
                lin.weight.data.copy_(orig.to(lin.weight.device, dtype=lin.weight.dtype))

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for k, mod in self.adapters.items():
            for s, p in enumerate(mod.lora_A):
                sd[f"adapter.{k}.A.{s}"] = p.detach().cpu().clone()
            for s, p in enumerate(mod.lora_B):
                sd[f"adapter.{k}.B.{s}"] = p.detach().cpu().clone()
        if self.bridge is not None:
            for n, p in self.bridge.named_parameters():
                sd[f"bridge.{n}"] = p.detach().cpu().clone()
        if self.loop1_attn_gate is not None:
            sd["loop1_attn_gate"] = self.loop1_attn_gate.detach().cpu().clone()
        if self.loop1_mlp_gate is not None:
            sd["loop1_mlp_gate"] = self.loop1_mlp_gate.detach().cpu().clone()
        return sd

    def load_adapter_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, mod in self.adapters.items():
                for s, p in enumerate(mod.lora_A):
                    p.copy_(sd[f"adapter.{k}.A.{s}"].to(p.device))
                for s, p in enumerate(mod.lora_B):
                    p.copy_(sd[f"adapter.{k}.B.{s}"].to(p.device))
            if self.bridge is not None:
                for n, p in self.bridge.named_parameters():
                    p.copy_(sd[f"bridge.{n}"].to(p.device))
            if self.loop1_attn_gate is not None and "loop1_attn_gate" in sd:
                self.loop1_attn_gate.copy_(sd["loop1_attn_gate"].to(self.loop1_attn_gate.device))
            if self.loop1_mlp_gate is not None and "loop1_mlp_gate" in sd:
                self.loop1_mlp_gate.copy_(sd["loop1_mlp_gate"].to(self.loop1_mlp_gate.device))


def compute_bpd_loop_atlas(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    examples_by_family: Dict[str, List[Tuple[str, str]]],
    max_per_family: int = 8,
    disable_thinking: bool = True,
) -> Dict[str, object]:
    """Exact Loop-Indexed BPD Attribution & Weight-Tying Loop-Conflict Atlas across all 154 decoder matrices.

    Uses the exact O(N^2) Gram identity on supervised answer/trace tokens:
        ||G_W^(t)||_F^2 = sum((G_y^(t) G_y^(t)^T) * (X^(t) X^(t)^T))
        <G_W^(0), G_W^(1)>_F = sum((G_y^(0) G_y^(1)^T) * (X^(0) X^(1)^T))
    Zero full-weight gradient matrices are materialized (<50 MB extra VRAM).
    """
    wrapper.eval()
    wrapper.freeze_base()
    device = next(wrapper.base_model.parameters()).device

    # Accumulators per (layer, proj): total & per-family
    stats: Dict[str, Dict[str, float]] = {}
    fam_energy: Dict[str, Dict[str, float]] = {fam: {} for fam in examples_by_family}

    for li in range(wrapper.n_phys):
        for pname in TARGET_PROJS:
            sub = "self_attn" if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            key = f"model.layers.{li}.{sub}.{pname}.weight"
            stats[key] = {"e0": 0.0, "e1": 0.0, "dot01": 0.0, "n": 0.0}
            for fam in examples_by_family:
                fam_energy[fam][key] = 0.0

    # Hook every target projection to capture Loop-0 and Loop-1 inputs and upstream gradients on supervised positions
    # Note: inside forward, layers run twice (loop 0 then loop 1) -> forward hook sees [call0, call1],
    # backward hook sees [call1_grad, call0_grad] in reverse!
    capture: Dict[str, Dict[str, List[torch.Tensor]]] = {}
    handles = []
    active_sup_mask: List[Optional[torch.Tensor]] = [None]

    def make_hooks(full_key: str):
        def fwd_hook(_mod, inp, _out):
            m = active_sup_mask[0]
            if m is None:
                return
            x = inp[0].detach()[0, m].float()  # [N_sup, d_in]
            capture[full_key]["x"].append(x)

        def bwd_hook(_mod, _gin, gout):
            m = active_sup_mask[0]
            if m is None or gout[0] is None:
                return
            g = gout[0].detach()[0, m].float()  # [N_sup, d_out]
            capture[full_key]["g"].append(g)

        return fwd_hook, bwd_hook

    for li in range(wrapper.n_phys):
        layer = wrapper.base_model.model.layers[li]
        for pname in TARGET_PROJS:
            sub = "self_attn" if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            full_key = f"model.layers.{li}.{sub}.{pname}.weight"
            parent = layer.self_attn if sub == "self_attn" else layer.mlp
            mod = getattr(parent, pname)
            fh, bh = make_hooks(full_key)
            handles.append(mod.register_forward_hook(fh))
            handles.append(mod.register_full_backward_hook(bh))

    loop_logit_stats = {fam: {"loop0_loss": [], "loop1_loss": [], "delta_loss": []} for fam in examples_by_family}

    try:
        for fam, pairs in examples_by_family.items():
            for prompt, target_trace in pairs[:max_per_family]:
                prefix = format_logic_prompt(tokenizer, prompt, disable_thinking=disable_thinking)
                p_ids = tokenizer.encode(prefix, add_special_tokens=False)
                t_ids = tokenizer.encode(target_trace, add_special_tokens=False) + [int(wrapper.config.eos_token_id)]
                # Focus BPD attribution on the reasoning + FINAL answer tokens (cap <= 96 target tokens)
                t_ids = t_ids[:96]
                full_ids = p_ids + t_ids
                inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
                sup_start = len(p_ids) - 1
                sup_mask = torch.zeros(inp.shape[1], dtype=torch.bool, device=device)
                sup_mask[sup_start:] = True

                # We need grad flowing through hidden states even though weights are frozen -> enable grad on embed out
                for k in stats:
                    capture[k] = {"x": [], "g": []}
                active_sup_mask[0] = sup_mask

                with torch.enable_grad():
                    # Run forward with requires_grad on embeddings so backward hooks fire at every layer!
                    emb = wrapper.base_model.model.embed_tokens(inp).detach().requires_grad_(True)
                    pos = torch.arange(inp.shape[1], device=device).unsqueeze(0)
                    cos, sin = wrapper._rope_cos_sin(pos, emb.dtype)
                    h = emb
                    loop_states = []
                    for lp in range(wrapper.num_loops):
                        wrapper._set_active_loop(lp)
                        for pidx, layer in enumerate(wrapper.base_model.model.layers):
                            h = wrapper._run_decoder_layer(layer, h, cos, sin, None, None, lp * wrapper.n_phys + pidx, lp, pidx)
                        if not wrapper.skip_loop_final_norm:
                            h_raw = h
                            h_normed = wrapper.base_model.model.norm(h)
                            if lp == 0 and wrapper.num_loops > 1 and wrapper.bridge is not None:
                                h = wrapper.bridge(h_raw, h_normed)
                            else:
                                h = h_normed
                        loop_states.append(h)

                    logits = wrapper.base_model.lm_head(loop_states[-1])
                    loss = F.cross_entropy(logits[0, sup_mask].float(), tgt[0, sup_mask])

                    with torch.no_grad():
                        logits0 = wrapper.base_model.lm_head(loop_states[0])
                        loss0 = F.cross_entropy(logits0[0, sup_mask].float(), tgt[0, sup_mask]).item()
                        loss1 = loss.item()
                        loop_logit_stats[fam]["loop0_loss"].append(loss0)
                        loop_logit_stats[fam]["loop1_loss"].append(loss1)
                        loop_logit_stats[fam]["delta_loss"].append(loss0 - loss1)

                    loss.backward()

                active_sup_mask[0] = None

                # Exact O(N^2) Gram accumulation for Loop 0 vs Loop 1
                for k, rec in capture.items():
                    if len(rec["x"]) != 2 or len(rec["g"]) != 2:
                        continue
                    x0, x1 = rec["x"][0], rec["x"][1]
                    # Backward fires in reverse order: g[0] is Loop 1, g[1] is Loop 0!
                    g1, g0 = rec["g"][0], rec["g"][1]
                    xx00 = x0 @ x0.T
                    xx11 = x1 @ x1.T
                    xx01 = x0 @ x1.T
                    gg00 = g0 @ g0.T
                    gg11 = g1 @ g1.T
                    gg01 = g0 @ g1.T
                    e0 = float((gg00 * xx00).sum().clamp_min(0.0).item())
                    e1 = float((gg11 * xx11).sum().clamp_min(0.0).item())
                    dot01 = float((gg01 * xx01).sum().item())
                    stats[k]["e0"] += e0
                    stats[k]["e1"] += e1
                    stats[k]["dot01"] += dot01
                    stats[k]["n"] += 1.0
                    fam_energy[fam][k] += e0 + e1

                capture.clear()
                torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()

    # Aggregate layer-level and module-level BPD scores + Loop-0 vs Loop-1 conflict cosines!
    per_tensor = {}
    per_layer = {li: {"e0": 0.0, "e1": 0.0, "dot01": 0.0, "conflict_score": 0.0, "total_energy": 0.0} for li in range(wrapper.n_phys)}
    for k, st in stats.items():
        n = max(st["n"], 1.0)
        e0 = st["e0"] / n
        e1 = st["e1"] / n
        dot01 = st["dot01"] / n
        denom = math.sqrt(max(e0 * e1, 1e-24))
        cos01 = max(-1.0, min(1.0, dot01 / denom)) if denom > 1e-12 else 0.0
        # Conflict energy = geometric mean energy * (1 - cos01) -> high where BOTH loops have strong opposing gradients!
        conflict_score = math.sqrt(max(e0 * e1, 0.0)) * (1.0 - cos01)
        per_tensor[k] = {
            "e0": e0,
            "e1": e1,
            "total_energy": e0 + e1,
            "loop_cos01": cos01,
            "conflict_score": conflict_score,
            "loop1_share": e1 / max(e0 + e1, 1e-24),
        }
        li = int(k.split(".")[2])
        per_layer[li]["e0"] += e0
        per_layer[li]["e1"] += e1
        per_layer[li]["dot01"] += dot01
        per_layer[li]["conflict_score"] += conflict_score
        per_layer[li]["total_energy"] += e0 + e1

    for li, d in per_layer.items():
        denom = math.sqrt(max(d["e0"] * d["e1"], 1e-24))
        d["loop_cos01"] = max(-1.0, min(1.0, d["dot01"] / denom)) if denom > 1e-12 else 0.0
        d["loop1_share"] = d["e1"] / max(d["total_energy"], 1e-24)

    ranked_layers_by_conflict = sorted(range(wrapper.n_phys), key=lambda li: per_layer[li]["conflict_score"], reverse=True)
    ranked_layers_by_energy = sorted(range(wrapper.n_phys), key=lambda li: per_layer[li]["total_energy"], reverse=True)
    ranked_tensors_by_conflict = sorted(per_tensor.keys(), key=lambda k: per_tensor[k]["conflict_score"], reverse=True)

    loop_lens_summary = {
        fam: {
            "mean_loop0_loss": sum(v["loop0_loss"]) / max(len(v["loop0_loss"]), 1),
            "mean_loop1_loss": sum(v["loop1_loss"]) / max(len(v["loop1_loss"]), 1),
            "mean_loop_gain_nats": sum(v["delta_loss"]) / max(len(v["delta_loss"]), 1),
        }
        for fam, v in loop_logit_stats.items()
    }

    return {
        "per_layer": {str(k): v for k, v in per_layer.items()},
        "per_tensor": per_tensor,
        "ranked_layers_by_conflict": ranked_layers_by_conflict,
        "ranked_layers_by_energy": ranked_layers_by_energy,
        "top20_tensors_by_conflict": ranked_tensors_by_conflict[:20],
        "loop_logit_lens": loop_lens_summary,
        "per_family_top_layers": {
            fam: sorted(
                range(wrapper.n_phys),
                key=lambda li: sum(fam_energy[fam][k] for k in stats if f".{li}." in k),
                reverse=True,
            )[:8]
            for fam in examples_by_family
        },
    }


class _NativeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        var = hs.pow(2).mean(-1, keepdim=True)
        return self.weight * (hs * torch.rsqrt(var + self.variance_epsilon)).to(input_dtype)


class _NativeNanbeigeAttn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        nh = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", h // nh)
        bias = bool(getattr(cfg, "attention_bias", False))
        self.q_proj = nn.Linear(h, nh * hd, bias=bias)
        self.k_proj = nn.Linear(h, nkv * hd, bias=bias)
        self.v_proj = nn.Linear(h, nkv * hd, bias=bias)
        self.o_proj = nn.Linear(nh * hd, h, bias=bias)


class _NativeNanbeigeMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)


class _NativeNanbeigeLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = _NativeNanbeigeAttn(cfg)
        self.mlp = _NativeNanbeigeMLP(cfg)
        self.input_layernorm = _NativeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = _NativeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


class _NativeNanbeigeInner(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([_NativeNanbeigeLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = _NativeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


class _NativeNanbeigeForCausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = _NativeNanbeigeInner(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)


def _load_native_nanbeige(model_dir: Path, device: str = "cuda") -> nn.Module:
    import json
    from types import SimpleNamespace
    from safetensors.torch import load_file

    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**cfg_dict)
    with torch.device("meta"):
        model = _NativeNanbeigeForCausalLM(cfg)
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    sd = {}
    for shard in sorted(set(idx["weight_map"].values())):
        sd.update(load_file(str(model_dir / shard), device="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Native Nanbeige load mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device=device, dtype=torch.bfloat16).eval()


def load_nanbeige43_bf16(model_dir: Path, device: str = "cuda", force_native: bool = True) -> Tuple[LoopedNanbeigeWrapper, AutoTokenizer]:
    """Load Nanbeige4.3-3B BF16 cleanly (~7.95 GB VRAM).

    Defaults to force_native=True to bypass upstream modeling_nanbeige.py's 11.8 GB preallocated
    [524288, 128] FP32 _cos_cached/_sin_cached buffers across 22 layers while loading every weight
    tensor bit-identically with strict=True.
    """
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    base = None
    if not force_native:
        try:
            base = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="eager",
            )
            # Strip unused 11.8 GB preallocated cos/sin buffers before moving to GPU!
            for layer in base.model.layers:
                re_mod = getattr(layer.self_attn, "rotary_emb", None)
                if re_mod is not None:
                    for buf_name in ("_cos_cached", "_sin_cached"):
                        if hasattr(re_mod, buf_name):
                            delattr(re_mod, buf_name)
            base = base.to(device).eval()
        except Exception as exc:
            print(f"[load_nanbeige43_bf16] HF trust_remote_code fallback to exact native loader ({type(exc).__name__}: {exc})", flush=True)
            base = None
    if base is None:
        base = _load_native_nanbeige(model_dir, device=device)
    return LoopedNanbeigeWrapper(base), tok
