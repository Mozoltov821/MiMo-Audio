"""Utility script to validate the Flax/NNX MiMo audio tokenizer weight loader.

Usage:
    python verify_flax_tokenizer.py

The script grabs the Xiaomi/Mimo-audio-tokenizer snapshot from the local
ModelScope cache, loads its PyTorch checkpoint into the Flax tokenizer, and
checks representative encoder/decoder weights (after applying the necessary
transpositions) to confirm that loading succeeded.
"""

from __future__ import annotations

import os
import pathlib
from typing import Optional

import numpy as np
import torch
import types
import sys
import importlib.machinery

if "flash_attn" not in sys.modules:
    stub = types.ModuleType("flash_attn")
    stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)

    def _missing_flash_attn(*args, **kwargs):
        raise RuntimeError("flash_attn is not installed; this script only checks Flax weights")

    stub.flash_attn_varlen_func = _missing_flash_attn
    sys.modules["flash_attn"] = stub

from src.mimo_audio_tokenizer.configuration_audio_tokenizer import MiMoAudioTokenizerConfig
from src.mimo_audio_tokenizer.modeling_audio_tokenizer_flax import FlaxMiMoAudioTokenizer


SNAPSHOT_DIR = pathlib.Path(
    os.environ.get(
        "MODELSCOPE_CACHE",
        pathlib.Path.home() / ".cache" / "modelscope" / "hub",
    )
) / "models" / "XiaomiMiMo" / "MiMo-Audio-Tokenizer"


def _find_file(base: pathlib.Path, candidates, suffixes) -> Optional[pathlib.Path]:
    for name in candidates:
        path = base / name
        if path.exists():
            return path
    for suffix in suffixes:
        files = list(base.rglob(f"*{suffix}"))
        if files:
            return files[0]
    return None


def _load_config(config_path: pathlib.Path) -> MiMoAudioTokenizerConfig:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return MiMoAudioTokenizerConfig.from_json_file(str(config_path))


def _load_state_dict(checkpoint_path: pathlib.Path):
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "safetensors is required to load .safetensors checkpoints"
            ) from exc

        return load_file(str(checkpoint_path))
    return torch.load(str(checkpoint_path), map_location="cpu")


def _resolve_paths() -> tuple[pathlib.Path, pathlib.Path]:
    snapshot_dir = SNAPSHOT_DIR
    if not snapshot_dir.exists():
        raise FileNotFoundError(
            f"Expected ModelScope snapshot under {snapshot_dir}. Set MODELSCOPE_CACHE if you use a custom cache root."
        )

    checkpoint_path = _find_file(
        snapshot_dir,
        [
            "pytorch_model.bin",
            "model.bin",
            "pytorch_model.pt",
            "model.pt",
            "pytorch_model.safetensors",
            "model.safetensors",
        ],
        suffixes=[".bin", ".pt", ".pth", ".safetensors"],
    )
    if checkpoint_path is None:
        raise FileNotFoundError(
            "Could not locate a PyTorch checkpoint in the Xiaomi/Mimo-audio-tokenizer snapshot"
        )

    config_path = _find_file(
        snapshot_dir,
        [
            "configuration_audio_tokenizer.json",
            "config.json",
        ],
        suffixes=[".json"],
    )
    if config_path is None:
        raise FileNotFoundError(
            "Could not locate a MiMoAudioTokenizer configuration JSON in the snapshot"
        )

    return checkpoint_path, config_path


def _assert_close(name: str, flax_value: np.ndarray, torch_value: np.ndarray, atol: float = 1e-5):
    if flax_value.shape != torch_value.shape:
        raise AssertionError(
            f"Shape mismatch for {name}: flax {flax_value.shape} vs torch {torch_value.shape}"
        )
    if not np.allclose(flax_value, torch_value, atol=atol):
        diff = np.max(np.abs(flax_value - torch_value))
        raise AssertionError(f"Value mismatch for {name}: max abs diff {diff}")


def _torch_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.to(torch.float32)
    return tensor.detach().cpu().numpy()


def main():
    checkpoint_path, config_path = _resolve_paths()
    cfg = _load_config(config_path)
    state_dict = _load_state_dict(checkpoint_path)

    # The Flax module handles weight initialization internally; rngs=None defaults to deterministic zeros.
    model = FlaxMiMoAudioTokenizer(cfg, rngs=None)
    model.load_pytorch_state_dict(state_dict)

    # Encoder conv1: PyTorch stores [out, in, kernel], Flax expects [kernel, in, out]
    flax_conv1 = np.array(model.encoder.conv1.kernel.value)
    torch_conv1 = _torch_to_numpy(state_dict["encoder.conv1.weight"]).transpose(2, 1, 0)
    _assert_close("encoder.conv1.kernel", flax_conv1, torch_conv1)

    # Decoder causal deconv kernel: PyTorch [in, out, kernel] -> Flax [kernel, out, in]
    flax_dconv2 = np.array(model.decoder.dconv2.conv.kernel.value)
    torch_dconv2 = _torch_to_numpy(state_dict["decoder.dconv2.conv.weight"]).transpose(2, 1, 0)
    _assert_close("decoder.dconv2.kernel", flax_dconv2, torch_dconv2)

    # Vocoder head linear projection: PyTorch linear weight [out, in] -> Flax Dense kernel [in, out]
    flax_head = np.array(model.decoder.vocoder.head.linear.kernel.value)
    torch_head = _torch_to_numpy(state_dict["decoder.vocoder.head.out.weight"]).T
    _assert_close("decoder.vocoder.head.linear", flax_head, torch_head)

    print("Verification successful: encoder and decoder weights match the PyTorch checkpoint.")


if __name__ == "__main__":
    main()
