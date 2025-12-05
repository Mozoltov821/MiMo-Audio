"""Compare torchaudio and JAX mel spectrogram implementations.

Run with `python tests/test_melspectrogram_consistency.py`.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torchaudio.transforms import MelSpectrogram

# Allow `import mimo_audio` without installing the package
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from mimo_audio.jax_melspectrogram import JaxMelSpectrogram  # noqa: E402


def compare_once(
    sample_rate: int = 24000,
    n_fft: int = 2048,
    hop_length: int = 300,
    win_length: int = 1200,
    f_min: float = 0.0,
    f_max: float = 12000.0,
    n_mels: int = 128,
    num_samples: int = 48000,
    atol: float = 5e-2,
    rtol: float = 2e-2,
) -> dict:
    torch_transform = MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        f_min=f_min,
        f_max=f_max,
        n_mels=n_mels,
        power=1.0,
        center=True,
    )
    jax_transform = JaxMelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        f_min=f_min,
        f_max=f_max,
        n_mels=n_mels,
        power=1.0,
        center=True,
    )

    torch.manual_seed(0)
    waveform = torch.randn(num_samples)

    reference = torch_transform(waveform.unsqueeze(0)).squeeze(0)
    candidate = torch.from_numpy(np.array(jax_transform(waveform))).to(reference.dtype)

    diff = (reference - candidate).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    if not torch.allclose(reference, candidate, atol=atol, rtol=rtol):
        raise AssertionError(
            f"Mel spectrogram mismatch: max diff={max_diff:.4e}, mean diff={mean_diff:.4e}"
        )

    return {
        "max_diff": max_diff,
        "mean_diff": mean_diff,
    }


if __name__ == "__main__":
    stats = compare_once()
    print(
        "JAX mel spectrogram matches torchaudio (max diff={max_diff:.4e}, "
        "mean diff={mean_diff:.4e}).".format(**stats)
    )
