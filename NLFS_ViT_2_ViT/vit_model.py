import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class PatchEmbedding(nn.Module):
    """
    Splits images into patches and embeds them.

    Args:
        img_size: Input image size (assumes square images)
        patch_size: Size of each patch (assumes square patches)
        in_channels: Number of input channels
        embed_dim: Dimension of patch embeddings
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        # Use Conv2d for patch embedding
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) - Input images

        Returns:
            (B, n_patches, embed_dim) - Patch embeddings
        """
        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2)  # (B, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention mechanism.

    Args:
        embed_dim: Dimension of embeddings
        num_heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, embed_dim) - Input tokens

        Returns:
            (B, N, embed_dim) - Output after attention
        """
        B, N, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_dropout(x)

        return x


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (Feed-Forward Network).

    Args:
        in_features: Input dimension
        hidden_features: Hidden layer dimension
        out_features: Output dimension
        dropout: Dropout rate
    """

    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer encoder block with attention and MLP.

    Args:
        embed_dim: Dimension of embeddings
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dim to embedding dim
        dropout: Dropout rate
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention with residual connection
        x = x + self.attn(self.norm1(x))

        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))

        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for image classification.

    Args:
        img_size: Input image size
        patch_size: Size of image patches
        in_channels: Number of input channels
        num_classes: Number of output classes
        embed_dim: Dimension of token embeddings
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dim to embedding dim
        dropout: Dropout rate
        use_pretrained: Whether to use pretrained weights (not implemented yet)
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3,
                 num_classes: int = 10, embed_dim: int = 768, depth: int = 12,
                 num_heads: int = 12, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 use_pretrained: bool = False):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches

        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Position embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        # Classification head
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

        # Initialize weights
        self._init_weights()

        if use_pretrained:
            print("Warning: Pretrained weights not implemented yet. Using random initialization.")

    def _init_weights(self):
        """Initialize weights following ViT paper."""
        # Initialize patch embedding
        nn.init.xavier_uniform_(self.patch_embed.proj.weight)
        nn.init.zeros_(self.patch_embed.proj.bias)

        # Initialize position embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Initialize classification head
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) - Input images

        Returns:
            (B, num_classes) - Class logits
        """
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)

        # Add class token
        cls_token = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat([cls_token, x], dim=1)  # (B, n_patches + 1, embed_dim)

        # Add position embeddings
        x = x + self.pos_embed
        x = self.pos_dropout(x)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Extract class token and apply classification head
        x = self.norm(x)
        cls_token_final = x[:, 0]  # (B, embed_dim)
        x = self.head(cls_token_final)  # (B, num_classes)

        return x


def create_vit_nano(img_size: int = 224, num_classes: int = 10, dropout: float = 0.1,
                    use_pretrained: bool = False) -> VisionTransformer:
    """
    Create a nano Vision Transformer (ViT-Nano) for ultra-fast loss function screening.

    Configuration:
        - Patch size: 16x16
        - Embedding dimension: 128
        - Depth: 4 layers
        - Attention heads: 4
        - MLP ratio: 3

    This model is ~8x smaller than ViT-Tiny and trains much faster,
    perfect for initial screening of evolved loss functions on H100.

    Args:
        img_size: Input image size
        num_classes: Number of output classes
        dropout: Dropout rate
        use_pretrained: Whether to use pretrained weights

    Returns:
        VisionTransformer model
    """
    return VisionTransformer(
        img_size=img_size,
        patch_size=4,
        in_channels=3,
        num_classes=num_classes,
        embed_dim=128,
        depth=4,
        num_heads=4,
        mlp_ratio=3.0,
        dropout=dropout,
        use_pretrained=use_pretrained
    )


def create_vit_small(img_size: int = 224, num_classes: int = 10, dropout: float = 0.0,
                     use_pretrained: bool = False) -> VisionTransformer:
    """
    Create a small Vision Transformer (ViT-Small).

    Configuration:
        - Patch size: 16x16
        - Embedding dimension: 384
        - Depth: 12 layers
        - Attention heads: 6
        - MLP ratio: 4

    Args:
        img_size: Input image size
        num_classes: Number of output classes
        dropout: Dropout rate
        use_pretrained: Whether to use pretrained weights

    Returns:
        VisionTransformer model
    """
    return VisionTransformer(
        img_size=img_size,
        patch_size=16,
        in_channels=3,
        num_classes=num_classes,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=dropout,
        use_pretrained=use_pretrained
    )


def create_vit_base(img_size: int = 224, num_classes: int = 10, dropout: float = 0.0,
                    use_pretrained: bool = False) -> VisionTransformer:
    """
    Create a base Vision Transformer (ViT-Base).

    Configuration:
        - Patch size: 16x16
        - Embedding dimension: 768
        - Depth: 12 layers
        - Attention heads: 12
        - MLP ratio: 4

    Args:
        img_size: Input image size
        num_classes: Number of output classes
        dropout: Dropout rate
        use_pretrained: Whether to use pretrained weights

    Returns:
        VisionTransformer model
    """
    return VisionTransformer(
        img_size=img_size,
        patch_size=16,
        in_channels=3,
        num_classes=num_classes,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=dropout,
        use_pretrained=use_pretrained
    )


def create_vit_tiny(img_size: int = 224, num_classes: int = 10, dropout: float = 0.0,
                    use_pretrained: bool = False) -> VisionTransformer:
    """
    Create a tiny Vision Transformer (ViT-Tiny) for faster experimentation.

    Configuration:
        - Patch size: 16x16
        - Embedding dimension: 192
        - Depth: 6 layers (reduced from 12)
        - Attention heads: 3
        - MLP ratio: 4

    Args:
        img_size: Input image size
        num_classes: Number of output classes
        dropout: Dropout rate
        use_pretrained: Whether to use pretrained weights

    Returns:
        VisionTransformer model
    """
    return VisionTransformer(
        img_size=img_size,
        patch_size=16,
        in_channels=3,
        num_classes=num_classes,
        embed_dim=192,
        depth=6,  # Reduced from 12
        num_heads=3,
        mlp_ratio=4.0,
        dropout=dropout,
        use_pretrained=use_pretrained
    )


if __name__ == "__main__":
    # Test the model
    model = create_vit_small(img_size=224, num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
