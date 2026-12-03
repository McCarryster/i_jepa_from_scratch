import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int) -> None:
        """Initializes the patch embedding layer.

        Args:
            img_size: Height and width of the (square) input image, in pixels.
            patch_size: Height and width of each (square) patch, in pixels.
            in_chans: Number of input image channels (3 for RGB).
            embed_dim: Output embedding dimension per patch.

        Raises:
            ValueError: If img_size is not evenly divisible by patch_size.
        """

        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} not divisible by patch_size {patch_size}")
        
        self.proj = nn.Conv2d(in_channels=in_chans, out_channels=embed_dim, kernel_size=patch_size, stride=patch_size)
        self.grid_h = img_size // patch_size
        self.grid_w = img_size // patch_size
        self.num_patches = self.grid_h * self.grid_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Patchifies and embeds a batch of images.

        Args:
            x: Image batch of shape (batch, in_chans, img_size, img_size).

        Returns:
            Patch embeddings of shape (batch, num_patches, embed_dim), in
            row-major patch order (same convention as masking.py).
        """

        x = self.proj(x)      # (batch, embed_dim, grid_h, grid_w)
        x = x.flatten(2)      # (batch, 192, 8, 8) -> (batch, 192, 64)
        x = x.transpose(1, 2) # (batch, 192, 64)   -> (batch, 64, 192)
        return x

# 0  1  2  3
# 4  5  6  7
# 8  9 10 11
# 12 13 14 15

class TransformerBlock(nn.Module):
    """One pre-norm transformer block: self-attention + MLP, each with a residual."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        """Initializes the block.

        Args:
            embed_dim: Token embedding dimension.
            num_heads: Number of self-attention heads. Must divide embed_dim.
            mlp_ratio: Width of the MLP's hidden layer, as a multiple of embed_dim.
        """

        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True) # batch_first means input is (batch, tokens, dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies self-attention then the MLP, each wrapped in a residual connection.

        Args:
            x: Token sequence of shape (batch, seq_len, embed_dim).

        Returns:
            Transformed token sequence, same shape as the input.
        """
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """
    Tiny Vision Transformer encoder (ViT), with no [CLS] token (as in I-JEPA paper).

    Used as both the context encoder and (an EMA copy of it as) the target
    encoder. Supports running on only a subset of patches via `patch_indices`,
    which is how the context encoder sees only the sparse, unmasked patches
    (not the full grid) while the target encoder sees all of them.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        """Initializes the encoder.

        Args:
            img_size: Height and width of the (square) input image, in pixels.
            patch_size: Height and width of each (square) patch, in pixels.
            in_chans: Number of input image channels.
            embed_dim: Token embedding dimension throughout the encoder.
            depth: Number of transformer blocks.
            num_heads: Number of self-attention heads per block.
            mlp_ratio: Width of each block's MLP hidden layer, as a multiple of embed_dim.
        """
        
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)


    def forward(self, x: torch.Tensor, patch_indices: torch.Tensor | None = None) -> torch.Tensor:
        """
        Encodes an image batch, optionally restricted to a subset of patches.

        Args:
            x: Image batch of shape (batch, in_chans, img_size, img_size).
            patch_indices: Optional 1D tensor of patch indices to keep (same
                indices applied to every image in the batch, matching the
                paper's batching convention from masking.py). If None, all
                patches are used (target-encoder usage).

        Returns:
            Encoded tokens of shape (batch, num_kept_patches, embed_dim).
        """

        tokens = self.patch_embed(x)
        tokens = tokens + self.pos_embed

        if patch_indices is not None:
            tokens = tokens[:, patch_indices, :]

        for block in self.blocks:
            tokens = block(tokens)

        return self.norm(tokens)




if __name__ == "__main__":
    encoder = ViTEncoder(img_size=32, patch_size=4, in_chans=3, embed_dim=192)
    images = torch.randn(2, 3, 32, 32)
    idx = torch.tensor([10, 11, 18])

    full = encoder(images)
    sparse = encoder(images, idx)
    print(full.shape)    # expect (2, 64, 192)
    print(sparse.shape)  # expect (2, 3, 192)

    # change patch 0, which is NOT in idx
    changed_images = images.clone()
    changed_images[:, :, 0:4, 0:4] += 1.0

    assert torch.allclose(encoder(changed_images, idx), sparse), "hidden patch leaked"
    assert not torch.equal(encoder(changed_images)[:, idx], full[:, idx])
    assert len(encoder.blocks) == 6
    assert full.mean(dim=-1).abs().max() < 1e-4, "final norm missing"

    block = TransformerBlock(embed_dim=192, num_heads=3)
    tokens = torch.randn(2, 64, 192)
    out = block(tokens)
    assert out.shape == tokens.shape

    changed = tokens.clone()
    changed[:, 10] += torch.randn(192)
    diff = (block(changed) - out).abs().sum(dim=(0, 2))
    print("tokens affected:", (diff > 1e-6).sum().item())
    print("block passed")