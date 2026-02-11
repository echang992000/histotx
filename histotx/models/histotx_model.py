"""
Main HistoTx model combining backbone, transformer, and prediction heads.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Literal, Optional, Tuple

from histotx.models.backbone import create_backbone, PatchEmbedding
from histotx.models.transformer import SpatialTransformerEncoder
from histotx.models.heads import GeneExpressionHead, CellLocationHead, CombinedHead


class HistoTxModel(nn.Module):
    """
    HistoTx: Transformer-based model for spatial transcriptomics prediction.
    
    Predicts gene expression levels and cell locations from H&E histology patches.
    
    Architecture:
    1. Backbone (ResNet50/ViT) extracts features from each patch
    2. Spatial Transformer processes patch sequences with positional encoding
    3. Prediction heads output gene expression and cell locations
    
    Args:
        n_genes: Number of genes to predict (default: 1000)
        backbone: Type of backbone ("resnet50" or "vit_small")
        embed_dim: Embedding dimension (default: 512)
        n_layers: Number of transformer layers (default: 8)
        n_heads: Number of attention heads (default: 8)
        mlp_ratio: MLP hidden dim ratio (default: 4.0)
        dropout: Dropout probability (default: 0.1)
        pretrained_backbone: Use pretrained backbone weights (default: True)
        n_cell_types: Number of cell types for deconvolution (default: 10)
        max_cells_per_spot: Maximum cells per spot (default: 50)
        predict_cells: Whether to predict cell locations (default: True)
    """
    
    def __init__(
        self,
        n_genes: int = 1000,
        backbone: Literal["resnet50", "vit_small"] = "resnet50",
        embed_dim: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pretrained_backbone: bool = True,
        n_cell_types: int = 10,
        max_cells_per_spot: int = 50,
        predict_cells: bool = True,
    ):
        super().__init__()
        
        self.n_genes = n_genes
        self.embed_dim = embed_dim
        self.predict_cells = predict_cells
        
        # Patch embedding (backbone + positional encoding)
        self.patch_embedding = PatchEmbedding(
            backbone_type=backbone,
            embed_dim=embed_dim,
            pretrained=pretrained_backbone,
        )
        
        # Spatial transformer encoder
        self.transformer = SpatialTransformerEncoder(
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=dropout,
            use_sinusoidal_pe=True,
        )
        
        # Prediction heads
        self.gene_head = GeneExpressionHead(
            embed_dim=embed_dim,
            n_genes=n_genes,
            dropout=dropout,
        )
        
        if predict_cells:
            self.cell_head = CellLocationHead(
                embed_dim=embed_dim,
                n_cell_types=n_cell_types,
                max_cells_per_spot=max_cells_per_spot,
                dropout=dropout,
            )
        else:
            self.cell_head = None
        
        # Store config
        self.config = {
            "n_genes": n_genes,
            "backbone": backbone,
            "embed_dim": embed_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "mlp_ratio": mlp_ratio,
            "dropout": dropout,
            "pretrained_backbone": pretrained_backbone,
            "n_cell_types": n_cell_types,
            "max_cells_per_spot": max_cells_per_spot,
            "predict_cells": predict_cells,
        }
    
    def forward(
        self,
        patches: Tensor,
        coordinates: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Forward pass of HistoTx model.
        
        Args:
            patches: Input patches of shape (batch_size, n_patches, 3, 224, 224)
            coordinates: Spatial coordinates of shape (batch_size, n_patches, 2)
            attention_mask: Optional attention mask
            
        Returns:
            Dictionary containing predictions:
            - expression: Gene expression (batch_size, n_patches, n_genes)
            - density: Cell density (if predict_cells)
            - cell_types: Cell type proportions (if predict_cells)
            - centroids: Cell centroid offsets (if predict_cells)
            - presence: Cell presence probabilities (if predict_cells)
        """
        # Extract patch embeddings with positional encoding
        embeddings = self.patch_embedding(patches, coordinates)
        
        # Process through transformer
        encoded = self.transformer(
            embeddings,
            coordinates=coordinates,
            attention_mask=attention_mask,
        )
        
        # Predict gene expression
        expression = self.gene_head(encoded)
        
        outputs = {"expression": expression}
        
        # Predict cell locations if enabled
        if self.predict_cells and self.cell_head is not None:
            density, cell_types, centroids, presence = self.cell_head(encoded)
            outputs.update({
                "density": density,
                "cell_types": cell_types,
                "centroids": centroids,
                "presence": presence,
            })
        
        return outputs
    
    def predict_expression(
        self,
        patches: Tensor,
        coordinates: Tensor,
    ) -> Tensor:
        """
        Predict only gene expression (faster for inference).
        
        Args:
            patches: Input patches
            coordinates: Spatial coordinates
            
        Returns:
            Gene expression predictions
        """
        embeddings = self.patch_embedding(patches, coordinates)
        encoded = self.transformer(embeddings, coordinates=coordinates)
        return self.gene_head(encoded)
    
    def get_attention_maps(
        self,
        patches: Tensor,
        coordinates: Tensor,
    ) -> list:
        """
        Get attention maps for visualization.
        
        Args:
            patches: Input patches
            coordinates: Spatial coordinates
            
        Returns:
            List of attention maps from each transformer layer
        """
        embeddings = self.patch_embedding(patches, coordinates)
        return self.transformer.get_attention_maps(embeddings, coordinates)
    
    def count_parameters(self) -> Dict[str, int]:
        """Count parameters in each component."""
        def count(module):
            return sum(p.numel() for p in module.parameters())
        
        return {
            "backbone": count(self.patch_embedding.backbone),
            "positional_encoder": count(self.patch_embedding.pos_encoder),
            "transformer": count(self.transformer),
            "gene_head": count(self.gene_head),
            "cell_head": count(self.cell_head) if self.cell_head else 0,
            "total": count(self),
        }
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "config": self.config,
            "state_dict": self.state_dict(),
        }, path)
    
    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "HistoTxModel":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


class HistoTxModelLite(nn.Module):
    """
    Lightweight version of HistoTx for faster inference.
    
    Uses a smaller backbone and fewer transformer layers.
    Suitable for quick predictions or resource-constrained environments.
    
    Args:
        n_genes: Number of genes to predict
        embed_dim: Embedding dimension (default: 256)
        n_layers: Number of transformer layers (default: 4)
    """
    
    def __init__(
        self,
        n_genes: int = 250,
        embed_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.n_genes = n_genes
        self.embed_dim = embed_dim
        
        # Use a lighter backbone
        self.patch_embedding = PatchEmbedding(
            backbone_type="resnet50",  # Could use MobileNet for even lighter
            embed_dim=embed_dim,
            pretrained=True,
        )
        
        self.transformer = SpatialTransformerEncoder(
            embed_dim=embed_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=2.0,  # Smaller MLP
            dropout=dropout,
        )
        
        self.gene_head = GeneExpressionHead(
            embed_dim=embed_dim,
            n_genes=n_genes,
            dropout=dropout,
        )
        
        self.config = {
            "n_genes": n_genes,
            "embed_dim": embed_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "dropout": dropout,
        }
    
    def forward(
        self,
        patches: Tensor,
        coordinates: Tensor,
    ) -> Tensor:
        """Forward pass returning only gene expression."""
        embeddings = self.patch_embedding(patches, coordinates)
        encoded = self.transformer(embeddings, coordinates=coordinates)
        return self.gene_head(encoded)
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "config": self.config,
            "state_dict": self.state_dict(),
        }, path)
    
    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "HistoTxModelLite":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
