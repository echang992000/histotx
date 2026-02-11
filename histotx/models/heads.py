"""
Prediction heads for HistoTx.

Implements heads for gene expression prediction and cell localization.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple


class GeneExpressionHead(nn.Module):
    """
    Prediction head for gene expression levels.
    
    Takes encoded features and predicts expression levels for target genes.
    Uses a 2-layer MLP with residual connection for better gradient flow.
    
    Args:
        embed_dim: Input embedding dimension
        n_genes: Number of genes to predict
        hidden_dim: Hidden layer dimension (default: 2 * embed_dim)
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        n_genes: int = 1000,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.n_genes = n_genes
        hidden_dim = hidden_dim or embed_dim * 2
        
        # 2-layer MLP with GELU activation
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Final projection to gene expression
        self.output_proj = nn.Linear(hidden_dim, n_genes)
        
        # Gene-specific scaling parameters (learnable)
        self.gene_scale = nn.Parameter(torch.ones(n_genes))
        self.gene_bias = nn.Parameter(torch.zeros(n_genes))
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Predict gene expression from encoded features.
        
        Args:
            x: Encoded features of shape (batch_size, n_spots, embed_dim)
            
        Returns:
            Gene expression predictions of shape (batch_size, n_spots, n_genes)
        """
        # Pass through MLP
        features = self.mlp(x)
        
        # Project to gene expression
        expression = self.output_proj(features)
        
        # Apply gene-specific scaling
        expression = expression * self.gene_scale + self.gene_bias
        
        return expression


class CellLocationHead(nn.Module):
    """
    Prediction head for cell localization.
    
    Predicts cell density and centroid offsets for each spot.
    Outputs include:
    - Cell density (number of cells per spot)
    - Cell type proportions (optional)
    - Centroid offsets relative to spot center
    
    Args:
        embed_dim: Input embedding dimension
        n_cell_types: Number of cell types to predict (default: 10)
        max_cells_per_spot: Maximum cells to predict per spot (default: 50)
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        n_cell_types: int = 10,
        max_cells_per_spot: int = 50,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.n_cell_types = n_cell_types
        self.max_cells_per_spot = max_cells_per_spot
        hidden_dim = hidden_dim or embed_dim * 2
        
        # Shared feature extraction
        self.shared_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Cell density prediction (scalar per spot)
        self.density_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # Ensure positive density
        )
        
        # Cell type proportion prediction (per spot)
        self.cell_type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_cell_types),
        )
        
        # Cell centroid offset prediction
        # Predicts (dx, dy) offsets for potential cell locations
        self.centroid_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_cells_per_spot * 2),  # x, y for each cell
        )
        
        # Cell presence probability (which predicted cells are real)
        self.presence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, max_cells_per_spot),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Predict cell locations from encoded features.
        
        Args:
            x: Encoded features of shape (batch_size, n_spots, embed_dim)
            
        Returns:
            Tuple of:
            - density: Cell density per spot (batch_size, n_spots, 1)
            - cell_types: Cell type proportions (batch_size, n_spots, n_cell_types)
            - centroids: Cell centroid offsets (batch_size, n_spots, max_cells, 2)
            - presence: Cell presence probabilities (batch_size, n_spots, max_cells)
        """
        batch_size, n_spots, _ = x.shape
        
        # Shared features
        features = self.shared_mlp(x)
        
        # Cell density
        density = self.density_head(features)  # (B, N, 1)
        
        # Cell type proportions (softmax for valid distribution)
        cell_types = torch.softmax(
            self.cell_type_head(features), dim=-1
        )  # (B, N, n_cell_types)
        
        # Cell centroid offsets
        centroids_flat = self.centroid_head(features)  # (B, N, max_cells * 2)
        centroids = centroids_flat.view(
            batch_size, n_spots, self.max_cells_per_spot, 2
        )
        # Apply tanh to constrain offsets to [-1, 1] (relative to spot size)
        centroids = torch.tanh(centroids)
        
        # Cell presence probabilities
        presence = torch.sigmoid(
            self.presence_head(features)
        )  # (B, N, max_cells)
        
        return density, cell_types, centroids, presence


class CombinedHead(nn.Module):
    """
    Combined prediction head for both gene expression and cell localization.
    
    Shares initial feature processing between tasks for efficiency.
    
    Args:
        embed_dim: Input embedding dimension
        n_genes: Number of genes to predict
        n_cell_types: Number of cell types
        max_cells_per_spot: Maximum cells per spot
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        n_genes: int = 1000,
        n_cell_types: int = 10,
        max_cells_per_spot: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.gene_head = GeneExpressionHead(
            embed_dim=embed_dim,
            n_genes=n_genes,
            dropout=dropout,
        )
        
        self.cell_head = CellLocationHead(
            embed_dim=embed_dim,
            n_cell_types=n_cell_types,
            max_cells_per_spot=max_cells_per_spot,
            dropout=dropout,
        )
    
    def forward(
        self,
        x: Tensor,
    ) -> dict:
        """
        Predict both gene expression and cell locations.
        
        Args:
            x: Encoded features of shape (batch_size, n_spots, embed_dim)
            
        Returns:
            Dictionary containing:
            - expression: Gene expression (batch_size, n_spots, n_genes)
            - density: Cell density (batch_size, n_spots, 1)
            - cell_types: Cell type proportions (batch_size, n_spots, n_cell_types)
            - centroids: Cell centroid offsets (batch_size, n_spots, max_cells, 2)
            - presence: Cell presence probabilities (batch_size, n_spots, max_cells)
        """
        # Gene expression
        expression = self.gene_head(x)
        
        # Cell localization
        density, cell_types, centroids, presence = self.cell_head(x)
        
        return {
            "expression": expression,
            "density": density,
            "cell_types": cell_types,
            "centroids": centroids,
            "presence": presence,
        }
