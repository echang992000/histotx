"""
Backbone feature extractors for HistoTx.

Provides ResNet50 and ViT-Small backbones for extracting features from histology patches.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional, Literal

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class ResNetBackbone(nn.Module):
    """
    ResNet50 backbone for histology patch feature extraction.
    
    Extracts 2048-dimensional features from 224x224 patches and projects
    them to a specified embedding dimension.
    
    Args:
        embed_dim: Output embedding dimension (default: 512)
        pretrained: Whether to use ImageNet pretrained weights (default: True)
        freeze_layers: Number of initial layers to freeze (default: 0)
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        pretrained: bool = True,
        freeze_layers: int = 0,
    ):
        super().__init__()
        
        # Load ResNet50 backbone
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 2048
        
        # Projection layer to embed_dim
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        
        # Freeze early layers if specified
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        self.embed_dim = embed_dim
    
    def _freeze_layers(self, num_layers: int):
        """Freeze the first num_layers of the backbone."""
        layers = list(self.backbone.children())
        for layer in layers[:min(num_layers, len(layers))]:
            for param in layer.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input patches.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Feature tensor of shape (batch_size, embed_dim)
        """
        features = self.backbone(x)  # (B, 2048, 1, 1)
        embeddings = self.projection(features)  # (B, embed_dim)
        return embeddings


class ViTBackbone(nn.Module):
    """
    Vision Transformer (ViT-Small) backbone for histology patch feature extraction.
    
    Uses timm library for ViT implementation. Extracts features using the CLS token
    and projects to a specified embedding dimension.
    
    Args:
        embed_dim: Output embedding dimension (default: 512)
        pretrained: Whether to use pretrained weights (default: True)
        model_name: Name of the ViT model to use (default: "vit_small_patch16_224")
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        pretrained: bool = True,
        model_name: str = "vit_small_patch16_224",
    ):
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError(
                "timm is required for ViT backbone. Install with: pip install timm"
            )
        
        # Load ViT backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
        )
        
        # Get the feature dimension from the model
        self.feature_dim = self.backbone.embed_dim
        
        # Projection layer to embed_dim
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        
        self.embed_dim = embed_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input patches.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Feature tensor of shape (batch_size, embed_dim)
        """
        features = self.backbone(x)  # (B, feature_dim)
        embeddings = self.projection(features)  # (B, embed_dim)
        return embeddings


def create_backbone(
    backbone_type: Literal["resnet50", "vit_small"] = "resnet50",
    embed_dim: int = 512,
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create a backbone.
    
    Args:
        backbone_type: Type of backbone ("resnet50" or "vit_small")
        embed_dim: Output embedding dimension
        pretrained: Whether to use pretrained weights
        **kwargs: Additional arguments passed to the backbone
        
    Returns:
        Backbone module
    """
    if backbone_type == "resnet50":
        return ResNetBackbone(embed_dim=embed_dim, pretrained=pretrained, **kwargs)
    elif backbone_type == "vit_small":
        return ViTBackbone(embed_dim=embed_dim, pretrained=pretrained, **kwargs)
    else:
        raise ValueError(f"Unknown backbone type: {backbone_type}")


class PatchEmbedding(nn.Module):
    """
    Combines backbone feature extraction with spatial positional encoding.
    
    This module:
    1. Extracts features from image patches using a CNN/ViT backbone
    2. Adds learned positional embeddings based on spatial coordinates
    
    Args:
        backbone_type: Type of backbone to use
        embed_dim: Embedding dimension
        pretrained: Whether to use pretrained backbone weights
        max_positions: Maximum number of positions for positional encoding
    """
    
    def __init__(
        self,
        backbone_type: Literal["resnet50", "vit_small"] = "resnet50",
        embed_dim: int = 512,
        pretrained: bool = True,
        max_positions: int = 10000,
    ):
        super().__init__()
        
        self.backbone = create_backbone(
            backbone_type=backbone_type,
            embed_dim=embed_dim,
            pretrained=pretrained,
        )
        
        self.embed_dim = embed_dim
        self.max_positions = max_positions
        
        # Learnable 2D positional encoding
        # We'll use a small MLP to convert (x, y) coordinates to positional embeddings
        self.pos_encoder = nn.Sequential(
            nn.Linear(2, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )
    
    def forward(
        self,
        patches: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract patch embeddings with positional encoding.
        
        Args:
            patches: Input patches of shape (batch_size, n_patches, 3, 224, 224)
            coordinates: Spatial coordinates of shape (batch_size, n_patches, 2)
            
        Returns:
            Embeddings of shape (batch_size, n_patches, embed_dim)
        """
        batch_size, n_patches = patches.shape[:2]
        
        # Reshape for backbone: (B * N, 3, 224, 224)
        patches_flat = patches.view(-1, *patches.shape[2:])
        
        # Extract features
        features = self.backbone(patches_flat)  # (B * N, embed_dim)
        features = features.view(batch_size, n_patches, -1)  # (B, N, embed_dim)
        
        # Normalize coordinates to [0, 1] range for stable positional encoding
        coords_normalized = coordinates.float()
        if coords_normalized.max() > 1.0:
            coords_normalized = coords_normalized / coords_normalized.max()
        
        # Add positional encoding
        pos_embeddings = self.pos_encoder(coords_normalized)  # (B, N, embed_dim)
        
        # Combine patch features and positional embeddings
        embeddings = features + pos_embeddings
        
        return embeddings
