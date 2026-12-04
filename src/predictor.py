import torch
import torch.nn as nn

from vit_encoder import TransformerBlock


class Predictor(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        num_patches: int,
        predictor_dim: int = 64,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        output_dim: int | None = None,
    ) -> None:
        """Initializes the predictor.

        Args:
            encoder_dim: Embedding dimension used by the context/target encoders.
            num_patches: Total number of patches in the grid (for the predictor's
                own positional embedding table).
            predictor_dim: Internal embedding dimension of the predictor.
            depth: Number of transformer blocks.
            num_heads: Number of self-attention heads per block.
            mlp_ratio: Width of each block's MLP hidden layer, as a multiple of predictor_dim.
            output_dim: Dimension to project predictions back up to. Defaults to
                encoder_dim (I-JEPA's own latent-prediction case). Pass a different
                value to reuse this same architecture as a pixel decoder (e.g.
                channels * patch_size^2) instead of a latent predictor.
        """

        super().__init__()
        output_dim = output_dim if output_dim is not None else encoder_dim
        self.context_proj = nn.Linear(encoder_dim, predictor_dim) # 192 -> 64
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_dim))
        
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.blocks = nn.ModuleList(
            [TransformerBlock(predictor_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(predictor_dim)
        self.out_proj = nn.Linear(predictor_dim, encoder_dim)

    def forward(
        self,
        context_tokens: torch.Tensor,   # (B, Nc, 192)  context encoder output
        context_indices: torch.Tensor,  # (Nc,)         where those came from
        target_indices: torch.Tensor,   # (Nt,)         what to predict
    ) -> torch.Tensor:                  # (B, Nt, output_dim)
        """Predicts embeddings at target_indices from context_tokens.

        Args:
            context_tokens: Context encoder output, shape (batch, num_context, encoder_dim).
            context_indices: Patch indices the context tokens came from, shape
                (num_context,). Used to look up their positional embeddings here
                (the predictor has its own positional embedding table, separate
                from the encoder's).
            target_indices: Patch indices to predict, shape (num_target,). May
                contain duplicates if target blocks overlap - each occurrence
                gets its own predicted output, matching the paper's loss, which
                sums over every (block, position) pair rather than deduplicating.

        Returns:
            Predicted embeddings at the target positions, shape
            (batch, num_target, output_dim) (output_dim set in __init__).
        """
        
        context = self.context_proj(context_tokens) + self.pos_embed[:, context_indices, :] # B, Nc, 64
        batch_size = context_tokens.shape[0]
        num_targets = target_indices.shape[0]
        mask_tokens = self.mask_token.expand(batch_size, num_targets, -1)
        mask_tokens = mask_tokens + self.pos_embed[:, target_indices, :]                    # B, Nt, 64

        sequence = torch.cat([context, mask_tokens], dim=1)                                 # B, Nc+Nt, 64

        for block in self.blocks:
            sequence = block(sequence)
        sequence = self.norm(sequence)
        sequence = self.out_proj(sequence)

        return sequence[:, context_tokens.shape[1]:, :]



if __name__ == "__main__":
    predictor = Predictor(encoder_dim=192, num_patches=64)
    assert predictor.context_proj.weight.shape == (64, 192)
    assert predictor.mask_token.shape == (1, 1, 64)
    assert predictor.pos_embed.shape == (1, 64, 64)
    assert len(predictor.blocks) == 4
    assert predictor.out_proj.weight.shape == (192, 64)
    print("init passed")

    context = torch.randn(2, 3, 192)
    context_idx = torch.tensor([10, 11, 18])
    target_idx = torch.tensor([27, 28])

    out = predictor(context, context_idx, target_idx)
    assert out.shape == (2, 2, 192), out.shape
    swapped = predictor(context, context_idx, target_idx.flip(0))
    assert torch.allclose(swapped, out.flip(1), atol=1e-5)
    assert not torch.equal(predictor(context + torch.randn_like(context), context_idx, target_idx), out)
    print("forward passed")