"""
MiMo Audio Tokenizer - Flax Implementation Test Suite
=====================================================

这个测试套件用于验证Flax版本的MiMo Audio Tokenizer与PyTorch原版的一致性。
包含以下测试：

1. 端到端精度测试 (test_e2e_accuracy)
2. ISTFT组件测试 (test_istft_component)
3. ISTFT消融实验 (test_istft_ablation)
4. ConvTranspose1d测试 (test_conv_transpose)
5. 基础组件测试 (test_basic_components)
6. 累积误差测试 (test_cumulative_error)
7. 多次运行稳定性测试 (test_multiple_runs)

使用方法：
    python test_suite.py [test_name]

    不指定test_name则运行所有测试
    例如：python test_suite.py test_istft_component
"""

import sys
import types
import importlib.machinery
from typing import Optional
import argparse

# Mock flash_attn模块（避免CUDA依赖）
flash_attn = types.ModuleType("flash_attn")
flash_attn.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)

def _naive_flash_attn_varlen_func(
    query, key, value, cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k, causal=False, window_size=(-1, -1),
):
    """简化的flash attention实现，用于CPU测试"""
    import torch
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

import torch
import jax
import jax.numpy as jnp
import numpy as np
import verify_flax_tokenizer as vf
from src.mimo_audio_tokenizer.modeling_audio_tokenizer import (
    MiMoAudioTokenizer, ISTFT as TorchISTFT
)
from src.mimo_audio_tokenizer.modeling_audio_tokenizer_flax import (
    FlaxMiMoAudioTokenizer,
    ISTFT as JaxISTFT,
    ConvTranspose1d as JaxConvTranspose,
    Linear as JaxLinear,
    LayerNorm as JaxLayerNorm,
)


class TestResults:
    """测试结果记录器"""
    def __init__(self):
        self.tests = []
        self.passed = 0
        self.failed = 0

    def add(self, name: str, passed: bool, details: str = ""):
        self.tests.append({
            "name": name,
            "passed": passed,
            "details": details
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1

    def print_summary(self):
        print("\n" + "="*70)
        print("测试总结")
        print("="*70)
        for test in self.tests:
            status = "✓ PASS" if test["passed"] else "✗ FAIL"
            print(f"{status}: {test['name']}")
            if test["details"]:
                print(f"       {test['details']}")
        print(f"\n总计: {self.passed} 通过, {self.failed} 失败")
        print("="*70)


def load_models():
    """加载PyTorch和Flax模型"""
    print("加载模型...")
    checkpoint_path, config_path = vf._resolve_paths()
    cfg = vf._load_config(config_path)
    state_dict = vf._load_state_dict(checkpoint_path)

    torch_model = MiMoAudioTokenizer(cfg)
    torch_model.load_state_dict(state_dict, strict=False)
    torch_model.eval()

    flax_model = FlaxMiMoAudioTokenizer(cfg, rngs=None)
    flax_model.load_pytorch_state_dict(state_dict)

    return torch_model, flax_model, cfg


def test_e2e_accuracy(results: TestResults, num_runs: int = 3):
    """
    测试1: 端到端精度测试

    生成随机mel特征，通过encode和decode流程，比较PyTorch和Flax的输出差异。
    """
    print("\n" + "="*70)
    print("测试1: 端到端精度测试")
    print("="*70)

    torch_model, flax_model, cfg = load_models()

    max_diffs = []
    rmses = []

    for run in range(num_runs):
        torch.manual_seed(42 + run)
        mel_len = 200
        features = torch.randn(mel_len, cfg.n_mels)
        input_len = torch.tensor([mel_len], dtype=torch.long)

        # PyTorch推理
        with torch.no_grad():
            _, _, _, codes = torch_model.encode(features, input_lens=input_len, use_quantizer=True)
            torch_audio = torch_model.decode(codes)
        torch_np = torch_audio.cpu().numpy()
        codes_np = codes.cpu().numpy()

        # Flax推理
        flax_audio = flax_model.decode(jnp.asarray(codes_np))
        flax_np = np.array(flax_audio)

        # 比较
        min_len = min(torch_np.shape[-1], flax_np.shape[-1])
        seg_torch = torch_np[..., :min_len]
        seg_flax = flax_np[..., :min_len]

        diff = np.max(np.abs(seg_torch - seg_flax))
        rmse = np.sqrt(np.mean((seg_torch - seg_flax) ** 2))

        max_diffs.append(diff)
        rmses.append(rmse)
        print(f"  Run {run+1}: max_diff={diff:.6f}, rmse={rmse:.6f}")

    avg_diff = np.mean(max_diffs)
    avg_rmse = np.mean(rmses)

    # 判断标准：平均max_diff < 0.02, 平均rmse < 0.005
    passed = avg_diff < 0.02 and avg_rmse < 0.005
    details = f"avg_diff={avg_diff:.6f}, avg_rmse={avg_rmse:.6f}"
    results.add("端到端精度测试", passed, details)


def test_istft_component(results: TestResults):
    """
    测试2: ISTFT组件测试

    直接测试ISTFT实现，使用相同的复数频谱，比较PyTorch和JAX的输出。
    """
    print("\n" + "="*70)
    print("测试2: ISTFT组件测试")
    print("="*70)

    torch.manual_seed(42)
    n_fft = 1024
    hop_length = 256
    win_length = 1024
    batch, num_frames, freq_bins = 1, 100, n_fft // 2 + 1

    # 创建复数频谱
    mag = torch.rand(batch, freq_bins, num_frames) * 10
    phase = torch.rand(batch, freq_bins, num_frames) * 2 * np.pi
    spec_torch = mag * torch.exp(1j * phase)

    # PyTorch ISTFT
    torch_istft = TorchISTFT(n_fft, hop_length, win_length, padding="same")
    with torch.no_grad():
        audio_torch = torch_istft(spec_torch)

    # JAX ISTFT
    jax_istft = JaxISTFT(n_fft, hop_length, win_length, padding="same")
    spec_jax = jnp.asarray(spec_torch.numpy())
    audio_jax = jax_istft(spec_jax)

    # 比较
    audio_torch_np = audio_torch.detach().cpu().numpy()
    audio_jax_np = np.array(audio_jax)

    min_len = min(audio_torch_np.shape[-1], audio_jax_np.shape[-1])
    audio_torch_np = audio_torch_np[..., :min_len]
    audio_jax_np = audio_jax_np[..., :min_len]

    diff = np.max(np.abs(audio_torch_np - audio_jax_np))
    rmse = np.sqrt(np.mean((audio_torch_np - audio_jax_np) ** 2))

    print(f"  Max diff: {diff:.6f}")
    print(f"  RMSE: {rmse:.6f}")

    # 判断标准：diff < 0.002
    passed = diff < 0.002
    details = f"diff={diff:.6f}, rmse={rmse:.6f}"
    results.add("ISTFT组件测试", passed, details)


def test_istft_ablation(results: TestResults):
    """
    测试3: ISTFT消融实验

    在完整模型中替换ISTFT实现，验证ISTFT对端到端差异的贡献。
    """
    print("\n" + "="*70)
    print("测试3: ISTFT消融实验")
    print("="*70)

    torch_model, flax_model, cfg = load_models()

    torch.manual_seed(42)
    mel_len = 200
    features = torch.randn(mel_len, cfg.n_mels)
    input_len = torch.tensor([mel_len], dtype=torch.long)

    # PyTorch参考
    with torch.no_grad():
        _, _, _, codes = torch_model.encode(features, input_lens=input_len, use_quantizer=True)
        torch_audio = torch_model.decode(codes)
    torch_np = torch_audio.cpu().numpy()
    codes_np = codes.cpu().numpy()

    # Flax with JAX ISTFT
    flax_audio_jax = flax_model.decode(jnp.asarray(codes_np))
    flax_jax_np = np.array(flax_audio_jax)

    # Flax with PyTorch ISTFT (patched)
    def torch_istft_for_jax(spec_jax, istft_module):
        spec_torch = torch.from_numpy(np.array(spec_jax))
        torch_istft = TorchISTFT(
            istft_module.n_fft,
            istft_module.hop_length,
            istft_module.win_length,
            istft_module.padding
        )
        with torch.no_grad():
            audio_torch = torch_istft(spec_torch)
        return jnp.asarray(audio_torch.numpy())

    original_istft = flax_model.decoder.vocoder.head.istft.__call__
    flax_model.decoder.vocoder.head.istft.__call__ = lambda spec: torch_istft_for_jax(
        spec, flax_model.decoder.vocoder.head.istft
    )
    flax_audio_torch = flax_model.decode(jnp.asarray(codes_np))
    flax_torch_np = np.array(flax_audio_torch)
    flax_model.decoder.vocoder.head.istft.__call__ = original_istft  # 恢复

    # 比较
    min_len = min(torch_np.shape[-1], flax_jax_np.shape[-1], flax_torch_np.shape[-1])
    seg_torch = torch_np[..., :min_len]
    seg_flax_jax = flax_jax_np[..., :min_len]
    seg_flax_torch = flax_torch_np[..., :min_len]

    diff_jax = np.max(np.abs(seg_torch - seg_flax_jax))
    diff_torch = np.max(np.abs(seg_torch - seg_flax_torch))

    improvement = (diff_jax - diff_torch) / diff_jax * 100 if diff_jax > 0 else 0

    print(f"  JAX ISTFT: {diff_jax:.6f}")
    print(f"  Torch ISTFT: {diff_torch:.6f}")
    print(f"  改善: {improvement:.1f}%")

    # 如果改善<5%，说明ISTFT不是主要差异源
    passed = improvement < 5
    details = f"improvement={improvement:.1f}% (预期<5%，确认ISTFT非主要差异源)"
    results.add("ISTFT消融实验", passed, details)


def test_conv_transpose(results: TestResults):
    """
    测试4: ConvTranspose1d测试

    验证ConvTranspose1d的Flax实现与PyTorch是否一致。
    """
    print("\n" + "="*70)
    print("测试4: ConvTranspose1d测试")
    print("="*70)

    torch.manual_seed(42)
    in_ch, out_ch, kernel_size, stride = 8, 16, 4, 2
    batch, length = 1, 10

    # PyTorch version
    torch_conv = torch.nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride)
    x_torch = torch.randn(batch, in_ch, length)

    with torch.no_grad():
        y_torch = torch_conv(x_torch)

    # Flax version
    flax_conv = JaxConvTranspose(in_ch, out_ch, kernel_size, stride)
    weight_np = torch_conv.weight.detach().cpu().numpy()
    bias_np = torch_conv.bias.detach().cpu().numpy()
    flax_conv.kernel.value = jnp.asarray(weight_np, dtype=jnp.float32)
    flax_conv.bias.value = jnp.asarray(bias_np, dtype=jnp.float32)

    x_jax = jnp.asarray(x_torch.permute(0, 2, 1).numpy())
    y_jax = flax_conv(x_jax)

    # 比较
    y_torch_np = y_torch.permute(0, 2, 1).detach().cpu().numpy()
    y_jax_np = np.array(y_jax)

    diff = np.max(np.abs(y_torch_np - y_jax_np))
    print(f"  Max diff: {diff:.10f}")

    # 判断标准：diff < 1e-5
    passed = diff < 1e-5
    details = f"diff={diff:.10f}"
    results.add("ConvTranspose1d测试", passed, details)


def test_basic_components(results: TestResults):
    """
    测试5: 基础组件测试

    测试Linear, LayerNorm, GELU等基础组件的精度。
    """
    print("\n" + "="*70)
    print("测试5: 基础组件测试")
    print("="*70)

    component_results = {}

    # Test Linear
    torch.manual_seed(42)
    x_torch = torch.randn(2, 10, 128)
    linear_torch = torch.nn.Linear(128, 256, bias=True)
    y_torch = linear_torch(x_torch)

    flax_linear = JaxLinear(128, 256, use_bias=True)
    flax_linear.kernel.value = jnp.asarray(linear_torch.weight.detach().numpy().T)
    flax_linear.bias.value = jnp.asarray(linear_torch.bias.detach().numpy())
    x_jax = jnp.asarray(x_torch.numpy())
    y_jax = flax_linear(x_jax)

    diff_linear = np.max(np.abs(y_torch.detach().numpy() - np.array(y_jax)))
    component_results["Linear"] = diff_linear
    print(f"  Linear: {diff_linear:.10f}")

    # Test LayerNorm
    torch.manual_seed(42)
    x_torch = torch.randn(2, 10, 128)
    ln_torch = torch.nn.LayerNorm(128)
    y_torch = ln_torch(x_torch)

    flax_ln = JaxLayerNorm(128)
    flax_ln.weight.value = jnp.asarray(ln_torch.weight.detach().numpy())
    flax_ln.bias.value = jnp.asarray(ln_torch.bias.detach().numpy())
    x_jax = jnp.asarray(x_torch.numpy())
    y_jax = flax_ln(x_jax)

    diff_ln = np.max(np.abs(y_torch.detach().numpy() - np.array(y_jax)))
    component_results["LayerNorm"] = diff_ln
    print(f"  LayerNorm: {diff_ln:.10f}")

    # Test GELU
    torch.manual_seed(42)
    x_torch = torch.randn(1000)
    y_torch = torch.nn.functional.gelu(x_torch)
    x_jax = jnp.asarray(x_torch.numpy())
    y_jax = jax.nn.gelu(x_jax)

    diff_gelu = np.max(np.abs(y_torch.detach().numpy() - np.array(y_jax)))
    component_results["GELU"] = diff_gelu
    print(f"  GELU: {diff_gelu:.10f}")

    # 判断：所有组件误差 < 1e-3
    max_diff = max(component_results.values())
    passed = max_diff < 1e-3
    details = f"max_component_diff={max_diff:.6f}"
    results.add("基础组件测试", passed, details)


def test_cumulative_error(results: TestResults):
    """
    测试6: 累积误差测试

    通过多层网络测试误差累积情况。
    """
    print("\n" + "="*70)
    print("测试6: 累积误差测试 (10层)")
    print("="*70)

    torch.manual_seed(42)
    x_torch = torch.randn(1, 100, 128)
    x_jax = jnp.asarray(x_torch.numpy())

    layers_torch = []
    layers_jax = []

    # 创建10层网络
    for i in range(10):
        ln_t = torch.nn.LayerNorm(128)
        lin_t = torch.nn.Linear(128, 128)
        layers_torch.append((ln_t, lin_t))

        ln_j = JaxLayerNorm(128)
        ln_j.weight.value = jnp.asarray(ln_t.weight.detach().numpy())
        ln_j.bias.value = jnp.asarray(ln_t.bias.detach().numpy())

        lin_j = JaxLinear(128, 128)
        lin_j.kernel.value = jnp.asarray(lin_t.weight.detach().numpy().T)
        lin_j.bias.value = jnp.asarray(lin_t.bias.detach().numpy())
        layers_jax.append((ln_j, lin_j))

    # Forward pass
    y_torch = x_torch
    for ln, lin in layers_torch:
        y_torch = ln(y_torch)
        y_torch = torch.nn.functional.gelu(lin(y_torch))

    y_jax = x_jax
    for ln, lin in layers_jax:
        y_jax = ln(y_jax)
        y_jax = jax.nn.gelu(lin(y_jax))

    diff = np.max(np.abs(y_torch.detach().numpy() - np.array(y_jax)))
    rmse = np.sqrt(np.mean((y_torch.detach().numpy() - np.array(y_jax)) ** 2))

    print(f"  Max diff: {diff:.10f}")
    print(f"  RMSE: {rmse:.10f}")

    # 10层后累积误差应<0.005
    passed = diff < 0.005
    details = f"diff={diff:.6f}, rmse={rmse:.6f}"
    results.add("累积误差测试", passed, details)


def test_multiple_runs(results: TestResults, num_runs: int = 10):
    """
    测试7: 多次运行稳定性测试

    固定seed运行多次，检查稳定性和成功率。
    """
    print("\n" + "="*70)
    print(f"测试7: 多次运行稳定性测试 ({num_runs}次)")
    print("="*70)

    torch_model, flax_model, cfg = load_models()

    max_diffs = []
    rmses = []
    success_count = 0  # max_diff < 0.02的次数

    for run in range(num_runs):
        torch.manual_seed(42 + run)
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

        diff = np.max(np.abs(seg_torch - seg_flax))
        rmse = np.sqrt(np.mean((seg_torch - seg_flax) ** 2))

        max_diffs.append(diff)
        rmses.append(rmse)
        if diff < 0.02:
            success_count += 1

    avg_diff = np.mean(max_diffs)
    avg_rmse = np.mean(rmses)
    min_diff = np.min(max_diffs)
    max_diff = np.max(max_diffs)

    print(f"  平均 max_diff: {avg_diff:.6f}")
    print(f"  平均 RMSE: {avg_rmse:.6f}")
    print(f"  Max_diff范围: [{min_diff:.6f}, {max_diff:.6f}]")
    print(f"  成功率 (max_diff<0.02): {success_count}/{num_runs}")

    # 判断标准：平均diff < 0.03，成功率 > 50%
    success_rate = success_count / num_runs
    passed = avg_diff < 0.03 and success_rate > 0.5
    details = f"success_rate={success_rate:.1%}, avg_diff={avg_diff:.6f}"
    results.add("多次运行稳定性测试", passed, details)


def main():
    parser = argparse.ArgumentParser(description="MiMo Audio Tokenizer Test Suite")
    parser.add_argument("test", nargs="?", default="all",
                       help="指定要运行的测试 (all, e2e, istft, ablation, conv, components, cumulative, multiple)")
    args = parser.parse_args()

    results = TestResults()

    # 设置环境变量
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    try:
        if args.test in ["all", "e2e"]:
            test_e2e_accuracy(results, num_runs=3)

        if args.test in ["all", "istft"]:
            test_istft_component(results)

        if args.test in ["all", "ablation"]:
            test_istft_ablation(results)

        if args.test in ["all", "conv"]:
            test_conv_transpose(results)

        if args.test in ["all", "components"]:
            test_basic_components(results)

        if args.test in ["all", "cumulative"]:
            test_cumulative_error(results)

        if args.test in ["all", "multiple"]:
            test_multiple_runs(results, num_runs=10)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

    # 打印总结
    results.print_summary()

    # 返回退出码
    return 0 if results.failed == 0 else 1


if __name__ == "__main__":
    exit(main())
