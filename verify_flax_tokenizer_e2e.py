"""End-to-end parity check between the PyTorch and Flax MiMo audio tokenizers."""

from __future__ import annotations

import numpy as np
import torch
import jax
import jax.numpy as jnp
import sys
import types
import importlib.machinery

# Provide a flash_attn stub so that the PyTorch implementation can run without the CUDA extension.
flash_attn = types.ModuleType("flash_attn")
flash_attn.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)


def _naive_flash_attn_varlen_func(
    query,
    key,
    value,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    causal=False,
    window_size=(-1, -1),
):
    scale = query.shape[-1] ** -0.5
    outputs = []
    batch = cu_seqlens_q.shape[0] - 1
    for b in range(batch):
        sq, eq = cu_seqlens_q[b].item(), cu_seqlens_q[b + 1].item()
        sk, ek = cu_seqlens_k[b].item(), cu_seqlens_k[b + 1].item()
        q = query[sq:eq].permute(1, 0, 2).float()
        k = key[sk:ek].permute(1, 0, 2).float()
        v = value[sk:ek].permute(1, 0, 2).float()
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if causal:
            idx = torch.arange(scores.shape[-2], device=scores.device)
            causal_mask = idx[:, None] < idx[None, :]
            scores = scores.masked_fill(causal_mask, float("-inf"))
        left, right = window_size
        if left >= 0 or right >= 0:
            seq_q, seq_k = scores.shape[-2], scores.shape[-1]
            q_pos = torch.arange(seq_q, device=scores.device)[:, None]
            k_pos = torch.arange(seq_k, device=scores.device)[None, :]
            valid = torch.ones_like(scores, dtype=torch.bool)
            if left >= 0:
                valid &= k_pos >= q_pos - left
            if right >= 0:
                valid &= k_pos <= q_pos + right
            scores = scores.masked_fill(~valid, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).permute(1, 0, 2)
        outputs.append(ctx)
    return torch.cat(outputs, dim=0).to(query.dtype)


flash_attn.flash_attn_varlen_func = _naive_flash_attn_varlen_func
sys.modules["flash_attn"] = flash_attn

import verify_flax_tokenizer as vf
from src.mimo_audio_tokenizer.modeling_audio_tokenizer import MiMoAudioTokenizer
from src.mimo_audio_tokenizer.modeling_audio_tokenizer_flax import FlaxMiMoAudioTokenizer


def main():
    checkpoint_path, config_path = vf._resolve_paths()
    cfg = vf._load_config(config_path)
    state_dict = vf._load_state_dict(checkpoint_path)

    torch_model = MiMoAudioTokenizer(cfg)
    missing, unexpected = torch_model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Mismatch when loading PyTorch weights. Missing: {missing}, Unexpected: {unexpected}")
    torch_model.eval()

    flax_model = FlaxMiMoAudioTokenizer(cfg, rngs=None)
    flax_model.load_pytorch_state_dict(state_dict)

    mel_len = 200
    features = torch.randn(mel_len, cfg.n_mels)
    input_len = torch.tensor([mel_len], dtype=torch.long)

    with torch.no_grad():
        _, _, _, codes = torch_model.encode(features, input_lens=input_len, use_quantizer=True)
        torch_audio = torch_model.decode(codes)
    torch_np = torch_audio.cpu().numpy()
    codes_np = codes.cpu().numpy()

    flax_audio = flax_model.decode(jnp.asarray(codes_np))
    flax_np = np.array(flax_audio)

    min_len = min(torch_np.shape[-1], flax_np.shape[-1])
    seg_torch = torch_np[..., :min_len]
    seg_flax = flax_np[..., :min_len]

    print(seg_flax)
    print(seg_torch)

    diff = np.max(np.abs(seg_torch - seg_flax))
    rmse = np.sqrt(np.mean((seg_torch - seg_flax) ** 2))

    if rmse > 0.2:
        raise AssertionError(f"Flax decode deviates from PyTorch reference (rmse={rmse:.4f}, max diff={diff:.4f})")

    print(
        f"PyTorch vs Flax decode check passed (rmse={rmse:.4f}, max diff={diff:.4f}, length={min_len})."
    )


if __name__ == "__main__":
    main()
