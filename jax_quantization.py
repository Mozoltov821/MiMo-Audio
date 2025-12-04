import typing as tp

import jax.numpy as jnp


class EuclideanCodebookJAX:
    """JAX implementation of Euclidean distance codebook for inference only.

    Args:
        codebook: Pre-trained codebook embeddings of shape (codebook_size, dim)
    """

    def __init__(self, codebook: jnp.ndarray):
        self.codebook = codebook
        self.codebook_size, self.dim = codebook.shape

    def preprocess(self, x: jnp.ndarray) -> jnp.ndarray:
        """Flatten input to (..., d) shape."""
        return x.reshape(-1, x.shape[-1])

    def quantize(self, x: jnp.ndarray) -> jnp.ndarray:
        """Quantize input by finding nearest codebook entries."""
        # Compute Euclidean distances: ||x - c||^2 = ||x||^2 - 2*x*c + ||c||^2
        x_norm = jnp.sum(x**2, axis=1, keepdims=True)
        c_norm = jnp.sum(self.codebook**2, axis=1, keepdims=True).T
        dot_product = x @ self.codebook.T

        distances = x_norm - 2 * dot_product + c_norm
        embed_ind = jnp.argmin(distances, axis=-1)
        return embed_ind

    def postprocess_emb(self, embed_ind: jnp.ndarray, shape: tp.Tuple) -> jnp.ndarray:
        """Reshape embed indices to match original input shape (excluding last dim)."""
        return embed_ind.reshape(*shape[:-1])

    def dequantize(self, embed_ind: jnp.ndarray) -> jnp.ndarray:
        """Dequantize indices back to continuous values."""
        return self.codebook[embed_ind]

    def encode(self, x: jnp.ndarray) -> jnp.ndarray:
        """Encode input to quantized indices."""
        shape = x.shape
        x = self.preprocess(x)
        embed_ind = self.quantize(x)
        return self.postprocess_emb(embed_ind, shape)

    def decode(self, embed_ind: jnp.ndarray) -> jnp.ndarray:
        """Decode indices back to continuous representation."""
        return self.dequantize(embed_ind)


class VectorQuantizationJAX:
    """JAX implementation of Vector Quantization for inference only.

    Args:
        codebook: Pre-trained codebook embeddings
        project_in_weight: Optional input projection weight matrix
        project_in_bias: Optional input projection bias
        project_out_weight: Optional output projection weight matrix
        project_out_bias: Optional output projection bias
    """

    def __init__(
        self,
        codebook: jnp.ndarray,
        project_in_weight: tp.Optional[jnp.ndarray] = None,
        project_in_bias: tp.Optional[jnp.ndarray] = None,
        project_out_weight: tp.Optional[jnp.ndarray] = None,
        project_out_bias: tp.Optional[jnp.ndarray] = None,
    ):
        self._codebook = EuclideanCodebookJAX(codebook)
        self.project_in_weight = project_in_weight
        self.project_in_bias = project_in_bias
        self.project_out_weight = project_out_weight
        self.project_out_bias = project_out_bias
        self.codebook_size = codebook.shape[0]

    @property
    def codebook(self) -> jnp.ndarray:
        return self._codebook.codebook

    def _apply_projection_in(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply input projection if available."""
        if self.project_in_weight is not None:
            x = x @ self.project_in_weight.T
            if self.project_in_bias is not None:
                x = x + self.project_in_bias
        return x

    def _apply_projection_out(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply output projection if available."""
        if self.project_out_weight is not None:
            x = x @ self.project_out_weight.T
            if self.project_out_bias is not None:
                x = x + self.project_out_bias
        return x

    def encode(self, x: jnp.ndarray) -> jnp.ndarray:
        """Encode input to quantized indices."""
        x = self._apply_projection_in(x)
        return self._codebook.encode(x)

    def decode(self, embed_ind: jnp.ndarray) -> jnp.ndarray:
        """Decode indices back to continuous representation."""
        quantize = self._codebook.decode(embed_ind)
        return self._apply_projection_out(quantize)


class ResidualVectorQuantizerJAX:
    """JAX implementation of Residual Vector Quantizer for inference only.

    Args:
        vq_layers: List of VectorQuantizationJAX instances for each quantization layer
    """

    def __init__(self, vq_layers: tp.List[VectorQuantizationJAX]):
        self.vq_layers = vq_layers
        self.n_q = len(vq_layers)

    def encode(
        self,
        x: jnp.ndarray,
        n_q: tp.Optional[int] = None,
        st: tp.Optional[int] = None
    ) -> jnp.ndarray:
        """Encode input using residual vector quantization.

        Args:
            x: Input tensor
            n_q: Number of quantizers to use (default: all)
            st: Starting quantizer index (default: 0)

        Returns:
            Stacked indices from all quantizers, shape (n_q, ...)
        """
        residual = x
        all_indices = []
        n_q = self.n_q if n_q is None else n_q
        st = 0 if st is None else st

        for layer in self.vq_layers[st:n_q]:
            indices = layer.encode(residual)
            quantized = layer.decode(indices)
            residual = residual - quantized
            all_indices.append(indices)

        return jnp.stack(all_indices)

    def decode(self, q_indices: jnp.ndarray, st: int = 0) -> jnp.ndarray:
        """Decode indices back to continuous representation.

        Args:
            q_indices: Stacked quantization indices, shape (n_q, ...)
            st: Starting quantizer index for decoding

        Returns:
            Reconstructed tensor by summing all quantized representations
        """
        # Initialize with zeros using the first layer to get the right shape
        first_indices = q_indices[0] if len(q_indices) > 0 else q_indices
        quantized_out = jnp.zeros_like(self.vq_layers[0].decode(first_indices))

        for i, indices in enumerate(q_indices):
            layer = self.vq_layers[st + i]
            quantized = layer.decode(indices)
            quantized_out = quantized_out + quantized

        return quantized_out

# 只在开发阶段使用，用于与原始版本比对
def convert_pytorch_to_jax(pytorch_model) -> ResidualVectorQuantizerJAX:
    """Convert a PyTorch ResidualVectorQuantizer to JAX version.

    Args:
        pytorch_model: PyTorch ResidualVectorQuantizer instance

    Returns:
        JAX version of the model with the same weights
    """
    vq_layers = []

    for layer in pytorch_model.vq.layers:
        # Extract codebook
        codebook = layer._codebook.embed.detach().cpu().numpy()

        # Extract projection weights if they exist
        project_in_weight = None
        project_in_bias = None
        project_out_weight = None
        project_out_bias = None

        if hasattr(layer.project_in, 'weight'):
            project_in_weight = layer.project_in.weight.detach().cpu().numpy()
            if layer.project_in.bias is not None:
                project_in_bias = layer.project_in.bias.detach().cpu().numpy()

        if hasattr(layer.project_out, 'weight'):
            project_out_weight = layer.project_out.weight.detach().cpu().numpy()
            if layer.project_out.bias is not None:
                project_out_bias = layer.project_out.bias.detach().cpu().numpy()

        # Create JAX layer
        jax_layer = VectorQuantizationJAX(
            codebook=jnp.array(codebook),
            project_in_weight=jnp.array(project_in_weight) if project_in_weight is not None else None,
            project_in_bias=jnp.array(project_in_bias) if project_in_bias is not None else None,
            project_out_weight=jnp.array(project_out_weight) if project_out_weight is not None else None,
            project_out_bias=jnp.array(project_out_bias) if project_out_bias is not None else None,
        )
        vq_layers.append(jax_layer)

    return ResidualVectorQuantizerJAX(vq_layers)