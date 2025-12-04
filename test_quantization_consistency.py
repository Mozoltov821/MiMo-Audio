"""Test script to verify consistency between PyTorch and JAX quantization implementations."""

import torch
import jax.numpy as jnp
import numpy as np
import sys
import os

# Direct import of quantization module to avoid __init__.py dependencies
import importlib.util

# Load quantization module directly
quantization_path = os.path.join(os.path.dirname(__file__), 'src', 'mimo_audio_tokenizer', 'quantization.py')
spec = importlib.util.spec_from_file_location("quantization", quantization_path)
quantization_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quantization_module)

# Load jax quantization module
jax_quantization_path = os.path.join(os.path.dirname(__file__), 'jax_quantization.py')
spec_jax = importlib.util.spec_from_file_location("jax_quantization", jax_quantization_path)
jax_quantization_module = importlib.util.module_from_spec(spec_jax)
spec_jax.loader.exec_module(jax_quantization_module)

# Extract classes
ResidualVectorQuantizer = quantization_module.ResidualVectorQuantizer
ResidualVectorQuantizerJAX = jax_quantization_module.ResidualVectorQuantizerJAX
convert_pytorch_to_jax = jax_quantization_module.convert_pytorch_to_jax

# 创建torch rvq
def create_test_model():
    """Create a test PyTorch ResidualVectorQuantizer model."""
    return ResidualVectorQuantizer(
        dimension=256,
        n_q=4,
        bins=1024,
        decay=0.99,
        kmeans_init=False,  # Use uniform init for deterministic testing
        threshold_ema_dead_code=0,  # Disable dead code expiration for testing
    )

# 测试rvq只有一层的情况下 torch版本和jax版本的结果是否一致
def test_single_layer_consistency():
    """Test consistency between PyTorch and JAX for a single VQ layer."""
    print("测试rvq只有一层的情况下 torch版本和jax版本的结果是否一致")

    # Create a simple single-layer model
    pytorch_model = ResidualVectorQuantizer(dimension=64, n_q=1, bins=16, kmeans_init=False)
    pytorch_model.eval()

    # Create test input
    batch_size, seq_len, dim = 2, 10, 64
    test_input = torch.randn(batch_size, seq_len, dim)

    # Get PyTorch results
    with torch.no_grad():
        torch_indices = pytorch_model.encode(test_input)
        torch_decoded = pytorch_model.decode(torch_indices)

    # Convert to JAX
    jax_model = convert_pytorch_to_jax(pytorch_model)

    # Get JAX results
    jax_input = jnp.array(test_input.numpy())
    jax_indices = jax_model.encode(jax_input)
    jax_decoded = jax_model.decode(jax_indices)

    # Compare results
    indices_match = np.allclose(torch_indices.numpy(), np.array(jax_indices), rtol=1e-5)
    decoded_match = np.allclose(torch_decoded.numpy(), np.array(jax_decoded), rtol=1e-5)

    print(f"Indices match: {indices_match}")
    print(f"Decoded match: {decoded_match}")
    print(f"Max indices diff: {np.max(np.abs(torch_indices.numpy() - np.array(jax_indices)))}")
    print(f"Max decoded diff: {np.max(np.abs(torch_decoded.numpy() - np.array(jax_decoded)))}")

    return indices_match and decoded_match


def test_multi_layer_consistency():
    """Test consistency between PyTorch and JAX for multi-layer RVQ."""
    print("\n测试rvq有多层的情况下 torch版本和jax版本的结果是否一致")

    # Create multi-layer model
    pytorch_model = create_test_model()
    pytorch_model.eval()

    # Create test input
    batch_size, seq_len, dim = 2, 20, 256
    test_input = torch.randn(batch_size, seq_len, dim)

    # Get PyTorch results
    with torch.no_grad():
        torch_indices = pytorch_model.encode(test_input)
        torch_decoded = pytorch_model.decode(torch_indices)

        # Test partial encoding
        torch_indices_partial = pytorch_model.encode(test_input, n_q=2)
        torch_decoded_partial = pytorch_model.decode(torch_indices_partial)

    # Convert to JAX
    jax_model = convert_pytorch_to_jax(pytorch_model)

    # Get JAX results
    jax_input = jnp.array(test_input.numpy())
    jax_indices = jax_model.encode(jax_input)
    jax_decoded = jax_model.decode(jax_indices)

    # Test partial encoding
    jax_indices_partial = jax_model.encode(jax_input, n_q=2)
    jax_decoded_partial = jax_model.decode(jax_indices_partial)

    # Compare results
    indices_match = np.allclose(torch_indices.numpy(), np.array(jax_indices), rtol=1e-5)
    decoded_match = np.allclose(torch_decoded.numpy(), np.array(jax_decoded), rtol=1e-5)

    indices_partial_match = np.allclose(torch_indices_partial.numpy(), np.array(jax_indices_partial), rtol=1e-5)
    decoded_partial_match = np.allclose(torch_decoded_partial.numpy(), np.array(jax_decoded_partial), rtol=1e-5)

    print(f"Full indices match: {indices_match}")
    print(f"Full decoded match: {decoded_match}")
    print(f"Partial indices match: {indices_partial_match}")
    print(f"Partial decoded match: {decoded_partial_match}")

    print(f"Max full indices diff: {np.max(np.abs(torch_indices.numpy() - np.array(jax_indices)))}")
    print(f"Max full decoded diff: {np.max(np.abs(torch_decoded.numpy() - np.array(jax_decoded)))}")
    print(f"Max partial indices diff: {np.max(np.abs(torch_indices_partial.numpy() - np.array(jax_indices_partial)))}")
    print(f"Max partial decoded diff: {np.max(np.abs(torch_decoded_partial.numpy() - np.array(jax_decoded_partial)))}")

    return all([indices_match, decoded_match, indices_partial_match, decoded_partial_match])


def test_different_codebook_sizes():
    """Test consistency with different codebook sizes per layer."""
    print("\n测试每层不同码本大小的情况下 torch版本和jax版本的结果是否一致")

    # Create model with different codebook sizes per layer
    pytorch_model = ResidualVectorQuantizer(
        dimension=128,
        n_q=3,
        bins=[512, 1024, 256],  # Different sizes for each layer
        decay=0.99,
        kmeans_init=False,
        threshold_ema_dead_code=0,
    )
    pytorch_model.eval()

    # Create test input
    batch_size, seq_len, dim = 2, 15, 128
    test_input = torch.randn(batch_size, seq_len, dim)

    # Get PyTorch results
    with torch.no_grad():
        torch_indices = pytorch_model.encode(test_input)
        torch_decoded = pytorch_model.decode(torch_indices)

    # Convert to JAX
    jax_model = convert_pytorch_to_jax(pytorch_model)

    # Get JAX results
    jax_input = jnp.array(test_input.numpy())
    jax_indices = jax_model.encode(jax_input)
    jax_decoded = jax_model.decode(jax_indices)

    # Compare results
    indices_match = np.allclose(torch_indices.numpy(), np.array(jax_indices), rtol=1e-5)
    decoded_match = np.allclose(torch_decoded.numpy(), np.array(jax_decoded), rtol=1e-5)

    print(f"Indices match: {indices_match}")
    print(f"Decoded match: {decoded_match}")
    print(f"Max indices diff: {np.max(np.abs(torch_indices.numpy() - np.array(jax_indices)))}")
    print(f"Max decoded diff: {np.max(np.abs(torch_decoded.numpy() - np.array(jax_decoded)))}")

    # Also check that codebook sizes are correctly preserved
    print(f"Layer codebook sizes:")
    for i, layer in enumerate(pytorch_model.vq.layers):
        pytorch_size = layer._codebook.codebook_size
        jax_size = jax_model.vq_layers[i].codebook_size
        print(f"  Layer {i}: PyTorch={pytorch_size}, JAX={jax_size}")

    return indices_match and decoded_match


def test_different_shapes():
    """Test consistency with different input shapes."""
    print("\nTesting different input shapes...")

    pytorch_model = create_test_model()
    pytorch_model.eval()
    jax_model = convert_pytorch_to_jax(pytorch_model)

    test_shapes = [
        (1, 10, 256),   # Single sequence
        (4, 5, 256),    # Small batch
        (2, 100, 256),  # Long sequence
    ]

    all_passed = True

    for shape in test_shapes:
        print(f"Testing shape {shape}...")
        test_input = torch.randn(*shape)

        # PyTorch
        with torch.no_grad():
            torch_indices = pytorch_model.encode(test_input)
            torch_decoded = pytorch_model.decode(torch_indices)

        # JAX
        jax_input = jnp.array(test_input.numpy())
        jax_indices = jax_model.encode(jax_input)
        jax_decoded = jax_model.decode(jax_indices)

        indices_match = np.allclose(torch_indices.numpy(), np.array(jax_indices), rtol=1e-5)
        decoded_match = np.allclose(torch_decoded.numpy(), np.array(jax_decoded), rtol=1e-5)

        shape_passed = indices_match and decoded_match
        all_passed = all_passed and shape_passed

        print(f"  Shape {shape} passed: {shape_passed}")

    return all_passed


def benchmark_performance():
    """Simple performance comparison (optional)."""
    print("\nRunning performance benchmark...")

    pytorch_model = create_test_model()
    pytorch_model.eval()
    jax_model = convert_pytorch_to_jax(pytorch_model)

    # Large input for benchmarking
    test_input = torch.randn(8, 1000, 256)
    jax_input = jnp.array(test_input.numpy())

    import time

    # PyTorch timing
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    start_time = time.time()
    with torch.no_grad():
        for _ in range(10):
            torch_indices = pytorch_model.encode(test_input)
            torch_decoded = pytorch_model.decode(torch_indices)
    pytorch_time = (time.time() - start_time) / 10

    # JAX timing (with compilation)
    start_time = time.time()
    for _ in range(10):
        jax_indices = jax_model.encode(jax_input)
        jax_decoded = jax_model.decode(jax_indices)
    jax_time = (time.time() - start_time) / 10

    print(f"PyTorch average time: {pytorch_time:.4f}s")
    print(f"JAX average time: {jax_time:.4f}s")
    print(f"JAX speedup: {pytorch_time / jax_time:.2f}x")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing PyTorch vs JAX Quantization Consistency")
    print("=" * 60)

    try:
        # Run consistency tests
        test1_passed = test_single_layer_consistency()
        test2_passed = test_multi_layer_consistency()
        test3_passed = test_different_codebook_sizes()
        test4_passed = test_different_shapes()

        print("\n" + "=" * 60)
        print("SUMMARY:")
        print(f"Single layer test:        {'PASSED' if test1_passed else 'FAILED'}")
        print(f"Multi-layer test:         {'PASSED' if test2_passed else 'FAILED'}")
        print(f"Different codebook sizes: {'PASSED' if test3_passed else 'FAILED'}")
        print(f"Different shapes test:    {'PASSED' if test4_passed else 'FAILED'}")

        overall_passed = all([test1_passed, test2_passed, test3_passed, test4_passed])
        print(f"\nOverall result:        {'PASSED' if overall_passed else 'FAILED'}")

        if overall_passed:
            print("\n✅ JAX implementation is consistent with PyTorch!")
            # Run benchmark
            benchmark_performance()
        else:
            print("\n❌ Tests failed. Check implementation for consistency issues.")

    except Exception as e:
        print(f"\n❌ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()