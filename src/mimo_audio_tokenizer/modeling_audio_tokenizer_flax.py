"""Flax NNX / JAX implementation of the MiMo audio tokenizer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np

from .configuration_audio_tokenizer import MiMoAudioTokenizerConfig

Array = jnp.ndarray


def _next_rng(rngs: Optional[nnx.Rngs], name: str = "params"):
    if rngs is None:
        return jax.random.PRNGKey(0)
    if isinstance(rngs, dict):
        key = rngs.get(name, None)
        if key is None:
            return jax.random.PRNGKey(0)
        new_key, ret = jax.random.split(key)
        rngs[name] = new_key
        return ret
    if hasattr(rngs, name):
        key = getattr(rngs, name)
        if key is None:
            return jax.random.PRNGKey(0)
        new_key, ret = jax.random.split(key)
        setattr(rngs, name, new_key)
        return ret
    if callable(getattr(rngs, name, None)):
        return getattr(rngs, name)()
    return jax.random.PRNGKey(0)


def _param_value(param):
    return param.value if isinstance(param, nnx.Param) else param


def _to_jnp(tensor, dtype=jnp.float32) -> Array:
    if tensor is None:
        return None
    if hasattr(tensor, "detach"):
        import torch

        tensor = tensor.detach()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(torch.float32)
        tensor = tensor.cpu().numpy()
    tensor = np.asarray(tensor)
    return jnp.asarray(tensor, dtype=dtype)


def _assign_param(param: nnx.Param, value: Array):
    if value is None:
        return
    param.value = value.astype(param.value.dtype)


def _get_tensor(state_dict: Mapping[str, object], key: str, required: bool = True):
    if key in state_dict:
        return state_dict[key]
    if required:
        raise KeyError(f"Missing key '{key}' in provided state dict")
    return None


def _default_activation(name: str) -> Callable[[Array], Array]:
    name = name.lower()
    if name == "relu":
        return jax.nn.relu
    if name in ("gelu", "gelu_new"):
        return jax.nn.gelu
    if name in ("silu", "swish"):
        return jax.nn.silu
    if name == "tanh":
        return jnp.tanh
    raise ValueError(f"Unsupported activation {name}")


def make_sequence_mask(lengths: Array, max_length: Optional[int] = None) -> Array:
    max_len = max_length or int(jnp.max(lengths))
    base = jnp.arange(max_len)[None, :]
    return base < lengths[:, None]


def get_position_ids(lengths: Array, max_length: Optional[int] = None) -> Array:
    max_len = max_length or int(jnp.max(lengths))
    base = jnp.arange(max_len)[None, :]
    return jnp.broadcast_to(base, (lengths.shape[0], max_len))


def rotate_half(x: Array) -> Array:
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rotary(x: Array, cos: Array, sin: Array) -> Array:
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    return (x * cos) + (rotate_half(x) * sin)


@dataclass
class EncoderOutput:
    hidden_states: Array
    packed_states: Array
    output_lengths: Array
    codes: Optional[Array]


@dataclass
class VocoderOutput:
    wav: Array
    wav_lengths: Array


@dataclass
class StreamingConfig:
    seg_point: int = field(default=60 * 25)
    process_seg_point: bool = field(default=True)
    left_overlap: int = field(default=10 * 25)
    right_overlap: int = field(default=40)
    seg_point_left_overlap: int = field(default=0)


@dataclass
class StreamingCache:
    hidden_states: Optional[List[Array]] = None
    processed_lengths: Optional[List[int]] = None


class RMSNorm(nnx.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=jnp.float32):
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.weight = nnx.Param(jnp.ones((dim,), dtype=dtype))

    def __call__(self, hidden_states: Array) -> Array:
        var = jnp.mean(jnp.square(hidden_states.astype(jnp.float32)), axis=-1, keepdims=True)
        hidden_states = hidden_states / jnp.sqrt(var + self.eps)
        return (_param_value(self.weight) * hidden_states).astype(self.dtype)

    def load_from_torch(self, weight):
        _assign_param(self.weight, _to_jnp(weight, dtype=self.weight.value.dtype))


class LayerNorm(nnx.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype=jnp.float32):
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.weight = nnx.Param(jnp.ones((dim,), dtype=dtype))
        self.bias = nnx.Param(jnp.zeros((dim,), dtype=dtype))

    def __call__(self, hidden_states: Array) -> Array:
        mean = jnp.mean(hidden_states, axis=-1, keepdims=True)
        var = jnp.var(hidden_states, axis=-1, keepdims=True)
        normalized = (hidden_states - mean) / jnp.sqrt(var + self.eps)
        return normalized * _param_value(self.weight) + _param_value(self.bias)

    def load_from_torch(self, weight, bias):
        _assign_param(self.weight, _to_jnp(weight, dtype=self.weight.value.dtype))
        _assign_param(self.bias, _to_jnp(bias, dtype=self.bias.value.dtype))


def build_norm(name: str, dim: int, dtype) -> nnx.Module:
    if name == "RMSNorm":
        return RMSNorm(dim, dtype=dtype)
    return LayerNorm(dim, dtype=dtype)


def _load_norm_module(module: nnx.Module, weight, bias=None):
    if isinstance(module, RMSNorm):
        module.load_from_torch(weight)
    elif isinstance(module, LayerNorm):
        module.load_from_torch(weight, bias)
    else:
        raise TypeError(f"Unsupported norm module: {type(module)}")


class RotaryEmbedding(nnx.Module):
    def __init__(self, base: float, dim: int, max_seq_len: int, rope_type: str = "default", dtype=jnp.float32):
        self.base = base
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.rope_type = rope_type
        self.dtype = dtype
        half_dim = dim // 2
        inv_freq = 1.0 / (self.base ** (jnp.arange(0, half_dim, dtype=jnp.float32) / float(half_dim)))
        self.inv_freq = inv_freq
        self.attention_scaling = 1.0

    def __call__(self, hidden_states: Array, position_ids: Array) -> Tuple[Array, Array]:
        freq = position_ids[..., None] * self.inv_freq[None, None, :]
        emb = jnp.concatenate([freq, freq], axis=-1)
        cos = jnp.cos(emb) * self.attention_scaling
        sin = jnp.sin(emb) * self.attention_scaling
        return cos.astype(hidden_states.dtype), sin.astype(hidden_states.dtype)


class Linear(nnx.Module):
    def __init__(self, in_dim: int, out_dim: int, use_bias: bool = True, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        key = _next_rng(rngs)
        scale = 1.0 / math.sqrt(max(1, in_dim))
        kernel = jax.random.normal(key, (in_dim, out_dim), dtype=dtype) * scale
        self.kernel = nnx.Param(kernel)
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((out_dim,), dtype=dtype))
        else:
            self.bias = None

    def __call__(self, x: Array) -> Array:
        y = jnp.matmul(x, _param_value(self.kernel))
        if self.bias is not None:
            y = y + _param_value(self.bias)
        return y

    def load_from_torch(self, weight, bias=None):
        w = _to_jnp(weight, dtype=self.kernel.value.dtype).T
        _assign_param(self.kernel, w)
        if self.bias is not None and bias is not None:
            _assign_param(self.bias, _to_jnp(bias, dtype=self.bias.value.dtype))


class Conv1d(nnx.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: str = "SAME", use_bias: bool = True, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.stride = stride
        self.padding = padding
        key = _next_rng(rngs)
        kshape = (kernel_size, in_channels, out_channels)
        scale = 1.0 / math.sqrt(in_channels * kernel_size)
        kernel = jax.random.normal(key, kshape, dtype=dtype) * scale
        self.kernel = nnx.Param(kernel)
        if use_bias:
            self.bias = nnx.Param(jnp.zeros((out_channels,), dtype=dtype))
        else:
            self.bias = None

    def __call__(self, x: Array) -> Array:
        y = jax.lax.conv_general_dilated(
            lhs=x,
            rhs=_param_value(self.kernel),
            window_strides=(self.stride,),
            padding=self.padding,
            dimension_numbers=("NHC", "HIO", "NHC"),
        )
        if self.bias is not None:
            y = y + _param_value(self.bias)
        return y

    def load_from_torch(self, weight, bias=None):
        w = _to_jnp(weight, dtype=self.kernel.value.dtype).transpose(2, 1, 0)
        _assign_param(self.kernel, w)
        if self.bias is not None and bias is not None:
            _assign_param(self.bias, _to_jnp(bias, dtype=self.bias.value.dtype))


class ConvTranspose1d(nnx.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.stride = stride
        key = _next_rng(rngs)
        kshape = (in_channels, out_channels, kernel_size)
        scale = 1.0 / math.sqrt(in_channels * kernel_size)
        kernel = jax.random.normal(key, kshape, dtype=dtype) * scale
        self.kernel = nnx.Param(kernel)
        self.bias = nnx.Param(jnp.zeros((out_channels,), dtype=dtype))

    def __call__(self, x: Array) -> Array:
        batch, length, channels = x.shape
        kernel = _param_value(self.kernel)
        kernel_size = kernel.shape[-1]
        up_len = (length - 1) * self.stride + 1
        idx = jnp.arange(length) * self.stride
        upsampled = jnp.zeros((batch, up_len, channels), dtype=x.dtype)
        upsampled = upsampled.at[:, idx, :].set(x)
        upsampled = jnp.pad(upsampled, ((0, 0), (kernel_size - 1, kernel_size - 1), (0, 0)))
        lhs = jnp.swapaxes(upsampled, 1, 2)
        rhs = jnp.flip(kernel, axis=-1).transpose(1, 0, 2)
        y = jax.lax.conv_general_dilated(
            lhs=lhs,
            rhs=rhs,
            window_strides=(1,),
            padding='VALID',
            dimension_numbers=('NCH', 'OIH', 'NCH'),
        )
        y = y + _param_value(self.bias)[None, :, None]
        y = jnp.swapaxes(y, 1, 2)
        return y

    def load_from_torch(self, weight, bias=None):
        w = _to_jnp(weight, dtype=self.kernel.value.dtype)
        _assign_param(self.kernel, w)
        if bias is not None:
            _assign_param(self.bias, _to_jnp(bias, dtype=self.bias.value.dtype))


class GroupNorm(nnx.Module):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, dtype=jnp.float32):
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((num_channels,), dtype=dtype))
        self.bias = nnx.Param(jnp.zeros((num_channels,), dtype=dtype))

    def __call__(self, x: Array) -> Array:
        batch, length, channels = x.shape
        x = x.reshape(batch, length, self.num_groups, channels // self.num_groups)
        mean = jnp.mean(x, axis=(1, 3), keepdims=True)
        var = jnp.var(x, axis=(1, 3), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape(batch, length, channels)
        return x * _param_value(self.weight) + _param_value(self.bias)

    def load_from_torch(self, weight, bias):
        _assign_param(self.weight, _to_jnp(weight, dtype=self.weight.value.dtype))
        _assign_param(self.bias, _to_jnp(bias, dtype=self.bias.value.dtype))


class ISTFT(nnx.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int, padding: str = "same", dtype=jnp.float32):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.padding = padding
        self.window = jnp.hanning(win_length).astype(dtype)
        self.pad = (self.win_length - self.hop_length) // 2 if padding == "same" else 0

    def __call__(self, spec: Array) -> Array:
        frames = jnp.fft.irfft(spec, n=self.n_fft, axis=1, norm="backward")
        frames = frames * self.window[None, :, None]
        frames = jnp.swapaxes(frames, 1, 2)
        batch, num_frames, _ = frames.shape
        output_size = (num_frames - 1) * self.hop_length + self.win_length
        audio = jnp.zeros((batch, output_size), dtype=frames.dtype)
        env = jnp.zeros_like(audio)
        window_sq = jnp.square(self.window)

        def body(i, carry):
            audio_acc, env_acc = carry
            start = i * self.hop_length
            frame = frames[:, i, :]
            current_audio = jax.lax.dynamic_slice(
                audio_acc,
                (0, start),
                (batch, self.win_length),
            )
            current_env = jax.lax.dynamic_slice(
                env_acc,
                (0, start),
                (batch, self.win_length),
            )
            updated_audio = current_audio + frame
            updated_env = current_env + window_sq
            audio_acc = jax.lax.dynamic_update_slice(audio_acc, updated_audio, (0, start))
            env_acc = jax.lax.dynamic_update_slice(env_acc, updated_env, (0, start))
            return audio_acc, env_acc

        audio, env = jax.lax.fori_loop(0, num_frames, body, (audio, env))
        env = jnp.maximum(env, 1e-11)
        audio = audio / env
        if self.pad > 0:
            audio = audio[:, self.pad : -self.pad]
        return audio


class ISTFTHead(nnx.Module):
    def __init__(self, dim: int, n_fft: int, hop_length: int, padding: str = "same", dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.linear = Linear(dim, n_fft + 2, dtype=dtype, rngs=rngs)
        self.istft = ISTFT(n_fft=n_fft, hop_length=hop_length, win_length=n_fft, padding=padding, dtype=dtype)

    def __call__(self, hidden_states: Array) -> Array:
        x = self.linear(hidden_states)
        x = jnp.swapaxes(x, 1, 2)
        mag, phase = jnp.split(x, 2, axis=1)
        mag = jnp.clip(jnp.exp(mag), a_max=1e2)
        real = jnp.cos(phase)
        imag = jnp.sin(phase)
        spec = mag * (real + 1j * imag)
        return self.istft(spec)


class Attention(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, window_size: Tuple[int, int], causal: bool, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.window_size = window_size
        self.causal = causal
        self.q_proj = Linear(embed_dim, embed_dim, use_bias=True, dtype=dtype, rngs=rngs)
        self.k_proj = Linear(embed_dim, embed_dim, use_bias=False, dtype=dtype, rngs=rngs)
        self.v_proj = Linear(embed_dim, embed_dim, use_bias=True, dtype=dtype, rngs=rngs)
        self.out_proj = Linear(embed_dim, embed_dim, dtype=dtype, rngs=rngs)

    def _window_mask(self, seq_len: int) -> Optional[Array]:
        left, right = self.window_size
        if left < 0 and right < 0:
            return None
        pos = jnp.arange(seq_len)
        rel = pos[None, :] - pos[:, None]
        mask = jnp.ones((seq_len, seq_len), dtype=bool)
        if left >= 0:
            mask &= rel >= -left
        if right >= 0:
            mask &= rel <= right
        return mask

    def __call__(self, x: Array, mask: Optional[Array], rope: Optional[Tuple[Array, Array]]) -> Array:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        def reshape(t):
            t = t.reshape(batch, seq_len, self.num_heads, self.head_dim)
            return jnp.swapaxes(t, 1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        if rope is not None:
            cos, sin = rope
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) * self.scale
        if mask is not None:
            scores = jnp.where(mask[:, None, None, :], scores, -1e9)
        if self.causal:
            causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
            scores = jnp.where(causal_mask, scores, -1e9)
        wmask = self._window_mask(seq_len)
        if wmask is not None:
            scores = jnp.where(wmask, scores, -1e9)
        weights = jax.nn.softmax(scores, axis=-1)
        context = jnp.einsum("bhqk,bhkd->bhqd", weights, v)
        context = jnp.swapaxes(context, 1, 2).reshape(batch, seq_len, self.embed_dim)
        out = self.out_proj(context)
        if mask is not None:
            out = out * mask[..., None]
        return out

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str):
        self.q_proj.load_from_torch(
            _get_tensor(state_dict, prefix + "q_proj.weight"),
            _get_tensor(state_dict, prefix + "q_proj.bias", required=False),
        )
        self.k_proj.load_from_torch(
            _get_tensor(state_dict, prefix + "k_proj.weight"),
            _get_tensor(state_dict, prefix + "k_proj.bias", required=False),
        )
        self.v_proj.load_from_torch(
            _get_tensor(state_dict, prefix + "v_proj.weight"),
            _get_tensor(state_dict, prefix + "v_proj.bias", required=False),
        )
        self.out_proj.load_from_torch(
            _get_tensor(state_dict, prefix + "out_proj.weight"),
            _get_tensor(state_dict, prefix + "out_proj.bias", required=False),
        )


class TransformerLayer(nnx.Module):
    def __init__(self, act: Callable[[Array], Array], d_model: int, attention_heads: int, ffn_dim: int, causal: bool, ln_type: str, attn_window_size: Tuple[int, int], dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.act = act
        self.self_attn = Attention(d_model, attention_heads, attn_window_size, causal, dtype=dtype, rngs=rngs)
        self.self_attn_layer_norm = build_norm(ln_type, d_model, dtype)
        self.final_layer_norm = build_norm(ln_type, d_model, dtype)
        self.fc1 = Linear(d_model, ffn_dim, dtype=dtype, rngs=rngs)
        self.fc2 = Linear(ffn_dim, d_model, dtype=dtype, rngs=rngs)

    def __call__(self, x: Array, mask: Optional[Array], rope: Optional[Tuple[Array, Array]]) -> Array:
        residual = x
        y = self.self_attn_layer_norm(x)
        y = self.self_attn(y, mask, rope)
        x = residual + y
        residual = x
        y = self.final_layer_norm(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        return residual + y

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str):
        self.self_attn.load_from_torch(state_dict, prefix + "self_attn.")
        _load_norm_module(
            self.self_attn_layer_norm,
            _get_tensor(state_dict, prefix + "self_attn_layer_norm.weight"),
            _get_tensor(state_dict, prefix + "self_attn_layer_norm.bias", required=False),
        )
        _load_norm_module(
            self.final_layer_norm,
            _get_tensor(state_dict, prefix + "final_layer_norm.weight"),
            _get_tensor(state_dict, prefix + "final_layer_norm.bias", required=False),
        )
        self.fc1.load_from_torch(
            _get_tensor(state_dict, prefix + "fc1.weight"),
            _get_tensor(state_dict, prefix + "fc1.bias", required=False),
        )
        self.fc2.load_from_torch(
            _get_tensor(state_dict, prefix + "fc2.weight"),
            _get_tensor(state_dict, prefix + "fc2.bias", required=False),
        )


class ResidualVectorQuantizer(nnx.Module):
    def __init__(self, dimension: int, n_q: int, bins: Sequence[int], dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.dimension = dimension
        self.n_q = n_q
        self.codebooks = []
        for i in range(n_q):
            size = bins[min(i, len(bins) - 1)]
            key = _next_rng(rngs)
            embed = jax.random.normal(key, (size, dimension), dtype=dtype)
            self.codebooks.append(nnx.Param(embed))

    def encode(self, hidden_states: Array, mask: Optional[Array] = None, n_q: Optional[int] = None) -> Tuple[Array, Array]:
        num_levels = n_q or self.n_q
        residual = hidden_states
        quantized = jnp.zeros_like(hidden_states)
        codes = []
        mask = None if mask is None else mask[..., None]
        for i in range(num_levels):
            codebook = _param_value(self.codebooks[i])
            dist = jnp.sum((residual[:, None, :] - codebook[None, :, :]) ** 2, axis=-1)
            idx = jnp.argmin(dist, axis=-1)
            chosen = codebook[idx]
            if mask is not None:
                chosen = chosen * mask
            quantized = quantized + chosen
            residual = residual - chosen
            codes.append(idx)
        return jnp.stack(codes, axis=0), quantized

    def decode(self, codes: Array) -> Array:
        num_levels = codes.shape[0]
        flat = codes.reshape(num_levels, -1)
        decoded = jnp.zeros((flat.shape[1], self.dimension), dtype=jnp.float32)
        for i in range(num_levels):
            codebook = _param_value(self.codebooks[i])
            decoded = decoded + codebook[flat[i]]
        return decoded.reshape(*codes.shape[1:], self.dimension)

    def load_from_torch(self, embeds: Sequence[Array]):
        for idx, value in enumerate(embeds):
            if idx >= len(self.codebooks):
                break
            _assign_param(self.codebooks[idx], _to_jnp(value, dtype=self.codebooks[idx].value.dtype))


class AudioEncoder(nnx.Module):
    def __init__(self, config: MiMoAudioTokenizerConfig, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.config = config
        self.conv1 = Conv1d(config.n_mels, config.d_model, kernel_size=config.kernel_size, padding="SAME", dtype=dtype, rngs=rngs)
        self.conv2 = Conv1d(config.d_model, config.d_model, kernel_size=config.kernel_size, stride=config.stride_size, padding="SAME", dtype=dtype, rngs=rngs)
        self.position_embedding = RotaryEmbedding(config.rope_theta, config.d_model // config.encoder_attention_heads, config.max_audio_seconds * config.sampling_rate // config.hop_length, config.rope_type, dtype=dtype)
        act = _default_activation(config.activation_function)
        self.layers = [
            TransformerLayer(act, config.d_model, config.encoder_attention_heads, config.encoder_ffn_dim, config.encoder_causal, config.ln_type, tuple(config.encoder_attn_window_size), dtype=dtype, rngs=rngs)
            for _ in range(config.encoder_layers)
        ]
        self.layer_norm = build_norm(config.ln_type, config.d_model, dtype)
        if config.avg_pooler != 1:
            self.down_sample_layer = Conv1d(config.d_model, config.d_model, kernel_size=config.avg_pooler, stride=config.avg_pooler, padding="SAME", use_bias=False, dtype=dtype, rngs=rngs)
            self.down_norm = build_norm(config.ln_type, config.d_model, dtype)
        else:
            self.down_sample_layer = None
            self.down_norm = None
        if config.num_quantizers:
            bins = config.codebook_size or [1024]
            self.quantizer = ResidualVectorQuantizer(config.d_model, config.num_quantizers, bins, dtype=dtype, rngs=rngs)
        else:
            self.quantizer = None

    def get_output_length(self, mel_len: Array) -> Array:
        tgt = mel_len + 3 - self.config.kernel_size
        return (tgt + 2 - self.config.kernel_size) // self.config.stride_size + 1

    def __call__(self, input_features: Array, input_lens: Array, use_quantizer: bool = True, n_q: Optional[int] = None) -> EncoderOutput:
        x = input_features
        x = jax.nn.gelu(self.conv1(x))
        x = jax.nn.gelu(self.conv2(x))
        lengths = self.get_output_length(input_lens)
        max_len = x.shape[1]
        mask = make_sequence_mask(lengths, max_len)
        pos = get_position_ids(lengths, max_len)
        rope = self.position_embedding(x, pos)
        skip = 0.0
        for idx, layer in enumerate(self.layers):
            x = layer(x, mask, rope)
            if self.config.encoder_skip_layer_id and idx == self.config.encoder_skip_layer_id - 1:
                skip = x
        x = x + skip
        x = self.layer_norm(x)
        if self.down_sample_layer is not None:
            x = jax.nn.gelu(self.down_sample_layer(x))
            lengths = (lengths // self.config.avg_pooler) + ((lengths % self.config.avg_pooler) != 0).astype(lengths.dtype)
            max_len = x.shape[1]
            mask = make_sequence_mask(lengths, max_len)
            x = self.down_norm(x)
        x = x * mask[..., None]
        packed = x.reshape(-1, self.config.d_model)
        mask_flat = mask.reshape(-1)
        codes = None
        if self.quantizer is not None and use_quantizer:
            codes, quantized = self.quantizer.encode(packed, mask=mask_flat, n_q=n_q)
            packed = quantized
        packed = packed.reshape(x.shape)
        return EncoderOutput(hidden_states=packed, packed_states=packed, output_lengths=lengths, codes=codes)

    def decode_vq(self, codes: Array) -> Array:
        if self.quantizer is None:
            raise ValueError("Quantizer disabled")
        return self.quantizer.decode(codes)

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str = "encoder."):
        self.conv1.load_from_torch(
            _get_tensor(state_dict, prefix + "conv1.weight"),
            _get_tensor(state_dict, prefix + "conv1.bias", required=False),
        )
        self.conv2.load_from_torch(
            _get_tensor(state_dict, prefix + "conv2.weight"),
            _get_tensor(state_dict, prefix + "conv2.bias", required=False),
        )
        for idx, layer in enumerate(self.layers):
            layer.load_from_torch(state_dict, f"{prefix}layers.{idx}.")
        _load_norm_module(
            self.layer_norm,
            _get_tensor(state_dict, prefix + "layer_norm.weight"),
            _get_tensor(state_dict, prefix + "layer_norm.bias", required=False),
        )
        if self.down_sample_layer is not None:
            self.down_sample_layer.load_from_torch(
                _get_tensor(state_dict, prefix + "down_sample_layer.0.weight"),
                _get_tensor(state_dict, prefix + "down_sample_layer.0.bias", required=False),
            )
            _load_norm_module(
                self.down_norm,
                _get_tensor(state_dict, prefix + "down_sample_norm.weight"),
                _get_tensor(state_dict, prefix + "down_sample_norm.bias", required=False),
            )
        if self.quantizer is not None:
            embeds = []
            for idx in range(self.quantizer.n_q):
                key = f"{prefix}quantizer.vq.layers.{idx}._codebook.embed"
                if key in state_dict:
                    embeds.append(state_dict[key])
            if embeds:
                self.quantizer.load_from_torch(embeds)


class CausalConvTranspose1d(nnx.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.conv = ConvTranspose1d(in_channels, out_channels, kernel_size, stride, dtype=dtype, rngs=rngs)
        self.norm = GroupNorm(1, out_channels, dtype=dtype)
        self.kernel_size = kernel_size
        self.stride = stride

    def __call__(self, x: Array, input_length: Array) -> Tuple[Array, Array]:
        y = self.conv(x)
        y = self.norm(y)
        trim = max(0, self.kernel_size - self.stride)
        if trim > 0:
            y = y[:, :-trim, :]
        output_len = (input_length - 1) * self.stride + self.kernel_size - trim
        return y, output_len

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str):
        self.conv.load_from_torch(
            _get_tensor(state_dict, prefix + "conv.weight"),
            _get_tensor(state_dict, prefix + "conv.bias", required=False),
        )
        self.norm.load_from_torch(
            _get_tensor(state_dict, prefix + "norm.weight"),
            _get_tensor(state_dict, prefix + "norm.bias", required=False),
        )


class TransformerVocos(nnx.Module):
    def __init__(self, config: MiMoAudioTokenizerConfig, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.config = config
        self.embeddings = Linear(config.n_mels, config.vocoder_dim, use_bias=False, dtype=dtype, rngs=rngs)
        self.position_embedding = RotaryEmbedding(config.rope_theta, config.vocoder_dim // config.vocoder_attention_heads, config.max_audio_seconds * config.sampling_rate // config.hop_length, config.rope_type, dtype=dtype)
        act = _default_activation(config.activation_function)
        self.layers = [
            TransformerLayer(act, config.vocoder_dim, config.vocoder_attention_heads, config.vocoder_intermediate_dim, False, config.ln_type, tuple(config.vocoder_attn_window_size), dtype=dtype, rngs=rngs)
            for _ in range(config.vocoder_num_layers)
        ]
        self.layer_norm = build_norm(config.ln_type, config.vocoder_dim, dtype)
        self.head = ISTFTHead(config.vocoder_dim, config.nfft, config.hop_length, config.vocoder_padding, dtype=dtype, rngs=rngs)

    def __call__(self, mels: Array, input_length: Array) -> VocoderOutput:
        x = self.embeddings(mels)
        mask = make_sequence_mask(input_length, x.shape[1])
        pos = get_position_ids(input_length, x.shape[1])
        rope = self.position_embedding(x, pos)
        for layer in self.layers:
            x = layer(x, mask, rope)
        x = self.layer_norm(x)
        x = x * mask[..., None]
        wav = self.head(x)
        wav_len = input_length * self.config.hop_length
        wav = wav[:, None, :]
        return VocoderOutput(wav=wav, wav_lengths=wav_len)

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str):
        self.embeddings.load_from_torch(
            _get_tensor(state_dict, prefix + "embeddings.weight"),
            _get_tensor(state_dict, prefix + "embeddings.bias", required=False),
        )
        for idx, layer in enumerate(self.layers):
            layer.load_from_torch(state_dict, f"{prefix}layers.{idx}.")
        _load_norm_module(
            self.layer_norm,
            _get_tensor(state_dict, prefix + "layer_norm.weight"),
            _get_tensor(state_dict, prefix + "layer_norm.bias", required=False),
        )
        self.head.linear.load_from_torch(
            _get_tensor(state_dict, prefix + "head.out.weight"),
            _get_tensor(state_dict, prefix + "head.out.bias", required=False),
        )
        window_key = prefix + "head.istft.window"
        if window_key in state_dict:
            self.head.istft.window = _to_jnp(state_dict[window_key], dtype=self.head.istft.window.dtype)


class AudioDecoder(nnx.Module):
    def __init__(self, config: MiMoAudioTokenizerConfig, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.config = config
        if config.avg_pooler != 1:
            self.dconv1 = CausalConvTranspose1d(config.d_model, config.d_model, config.avg_pooler, config.avg_pooler, dtype=dtype, rngs=rngs)
        else:
            self.dconv1 = None
        self.position_embedding = RotaryEmbedding(config.rope_theta, config.d_model // config.decoder_attention_heads, config.max_audio_seconds * config.sampling_rate // config.hop_length, config.rope_type, dtype=dtype)
        act = _default_activation(config.activation_function)
        self.layers = [
            TransformerLayer(act, config.d_model, config.decoder_attention_heads, config.decoder_ffn_dim, config.decoder_causal, config.ln_type, tuple(config.decoder_attn_window_size), dtype=dtype, rngs=rngs)
            for _ in range(config.decoder_layers)
        ]
        self.layer_norm = build_norm(config.ln_type, config.d_model, dtype)
        self.dconv2 = CausalConvTranspose1d(config.d_model, config.n_mels, config.decoder_kernel_size, config.decoder_stride_size, dtype=dtype, rngs=rngs)
        self.vocoder = TransformerVocos(config, dtype=dtype, rngs=rngs)

    def __call__(self, audio_embed: Array, input_length: Array) -> Array:
        x = audio_embed
        lengths = input_length
        if self.dconv1 is not None:
            x, lengths = self.dconv1(x, lengths)
        mask = make_sequence_mask(lengths, x.shape[1])
        pos = get_position_ids(lengths, x.shape[1])
        rope = self.position_embedding(x, pos)
        for layer in self.layers:
            x = layer(x, mask, rope)
        x = self.layer_norm(x)
        coarse, mel_lengths = self.dconv2(x, lengths)
        vocoder_out = self.vocoder(coarse, mel_lengths)
        return vocoder_out.wav

    def load_from_torch(self, state_dict: Mapping[str, Any], prefix: str = "decoder."):
        if self.dconv1 is not None:
            self.dconv1.load_from_torch(state_dict, prefix + "dconv1.")
        for idx, layer in enumerate(self.layers):
            layer.load_from_torch(state_dict, f"{prefix}layers.{idx}.")
        _load_norm_module(
            self.layer_norm,
            _get_tensor(state_dict, prefix + "layer_norm.weight"),
            _get_tensor(state_dict, prefix + "layer_norm.bias", required=False),
        )
        self.dconv2.load_from_torch(state_dict, prefix + "dconv2.")
        self.vocoder.load_from_torch(state_dict, prefix + "vocoder.")


class FlaxMiMoAudioTokenizer(nnx.Module):
    def __init__(self, config: MiMoAudioTokenizerConfig, dtype=jnp.float32, rngs: Optional[nnx.Rngs] = None):
        self.config = config
        self.encoder = AudioEncoder(config, dtype=dtype, rngs=rngs)
        self.decoder = AudioDecoder(config, dtype=dtype, rngs=rngs)
        self.downsample_rate = int(config.hop_length * 2 * config.avg_pooler)

    def __call__(self, mels: Array, input_lens: Array, use_quantizer: bool = True) -> Array:
        enc = self.encoder(mels, input_lens, use_quantizer=use_quantizer)
        return self.decoder(enc.hidden_states, enc.output_lengths)

    def encode(self, mels: Array, input_lens: Array, use_quantizer: bool = True, n_q: Optional[int] = None) -> EncoderOutput:
        return self.encoder(mels, input_lens, use_quantizer=use_quantizer, n_q=n_q)

    def decode(self, codes: Array) -> Array:
        hidden = self.encoder.decode_vq(codes)
        hidden = hidden[None, ...]
        lengths = jnp.array([hidden.shape[1]])
        return self.decoder(hidden, lengths)

    def streaming_decode(self, codes_chunks: Array, chunk_input_lengths: Sequence[int], history_cache: Optional[StreamingCache] = None, streaming_config: Optional[StreamingConfig] = None, last_chunk: bool = False):
        if history_cache is None:
            history_cache = StreamingCache()
        if streaming_config is None:
            streaming_config = StreamingConfig()
        hidden = self.encoder.decode_vq(codes_chunks)
        pointer = 0
        samples: List[Array] = []
        new_lengths: List[int] = []
        new_cache: List[Array] = []
        for idx, length in enumerate(chunk_input_lengths):
            sample = hidden[pointer : pointer + length]
            pointer += length
            if history_cache.hidden_states is not None:
                prev = history_cache.hidden_states[idx]
                sample = jnp.concatenate([prev, sample], axis=0)
                length = sample.shape[0]
            samples.append(sample)
            new_cache.append(sample)
            new_lengths.append(length)
        batch = len(samples)
        max_len = max(new_lengths)
        padded = []
        for sample in samples:
            pad = max_len - sample.shape[0]
            padded.append(jnp.pad(sample, ((0, pad), (0, 0))))
        decoder_in = jnp.stack(padded, axis=0)
        wavs = self.decoder(decoder_in, jnp.array(new_lengths))
        frames_per_token = self.config.avg_pooler * self.config.stride_size * self.config.hop_length
        processed: List[int] = []
        returned: List[Optional[Array]] = []
        for idx in range(batch):
            wav = wavs[idx]
            start = 0
            if history_cache.processed_lengths is not None:
                start = history_cache.processed_lengths[idx]
            if last_chunk:
                returned.append(wav[:, start * frames_per_token :])
                processed.append(new_lengths[idx])
                continue
            if new_lengths[idx] <= streaming_config.right_overlap:
                returned.append(None)
                processed.append(0)
                continue
            end = new_lengths[idx] - streaming_config.right_overlap
            clip = wav[:, start * frames_per_token : end * frames_per_token]
            returned.append(clip)
            new_processed = end
            if new_lengths[idx] > streaming_config.left_overlap:
                keep = streaming_config.left_overlap
                new_cache[idx] = new_cache[idx][-keep:]
                new_processed -= new_lengths[idx] - keep
            processed.append(new_processed)
        history_cache.hidden_states = new_cache
        history_cache.processed_lengths = processed
        return returned, history_cache

    def load_pytorch_state_dict(self, state_dict: Mapping[str, Any]):
        """Load a PyTorch MiMoAudioTokenizer state dict into this Flax/NNX module."""
        self.encoder.load_from_torch(state_dict, "encoder.")
        self.decoder.load_from_torch(state_dict, "decoder.")
