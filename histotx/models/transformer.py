"""
Spatial Transformer Encoder for HistoTx.

Implements a transformer encoder that captures spatial dependencies
between tissue patches in histology images.
"""

import math
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional


class SinusoidalPositionalEncoding(nn.Module):
    """
    2D Sinusoidal positional encoding for spatial coordinates.
    
    Encodes (x, y) coordinates using sinusoidal functions similar to
    the original transformer positional encoding, but extended to 2D.
    
    Args:
        embed_dim: Embedding dimension (must be divisible by 4)
        max_len: Maximum sequence length
        temperature: Temperature for the sinusoidal encoding
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        max_len: int = 10000,
        temperature: float = 10000.0,
    ):
        super().__init__()
        
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D encoding"
        
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.temperature = temperature
        
        # Pre-compute division terms
        dim_t = embed_dim // 4
        div_term = torch.exp(
            torch.arange(0, dim_t, dtype=torch.float32) * 
            (-math.log(temperature) / dim_t)
        )
        self.register_buffer("div_term", div_term)
    
    def forward(self, coordinates: Tensor) -> Tensor:
        """
        Compute 2D sinusoidal positional encoding.
        
        Args:
            coordinates: Spatial coordinates of shape (batch_size, n_positions, 2)
            
        Returns:
            Positional encoding of shape (batch_size, n_positions, embed_dim)
        """
        batch_size, n_positions, _ = coordinates.shape
        
        x = coordinates[:, :, 0:1]  # (B, N, 1)
        y = coordinates[:, :, 1:2]  # (B, N, 1)
        
        # Compute sinusoidal encoding for x and y
        div_term = self.div_term.view(1, 1, -1)  # (1, 1, D/4)
        
        pe_x_sin = torch.sin(x * div_term)  # (B, N, D/4)
        pe_x_cos = torch.cos(x * div_term)  # (B, N, D/4)
        pe_y_sin = torch.sin(y * div_term)  # (B, N, D/4)
        pe_y_cos = torch.cos(y * div_term)  # (B, N, D/4)
        
        # Concatenate to form full positional encoding
        pe = torch.cat([pe_x_sin, pe_x_cos, pe_y_sin, pe_y_cos], dim=-1)
        
        return pe


class TransformerEncoderLayer(nn.Module):
    """
    Pre-norm Transformer encoder layer.
    
    Uses pre-normalization (LayerNorm before attention/FFN) for
    more stable training, following modern transformer practices.
    
    Args:
        embed_dim: Embedding dimension
        n_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dim to embed_dim
        dropout: Dropout probability
        attention_dropout: Dropout probability for attention weights
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        
        # Pre-norm for attention
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Multi-head self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        
        # Pre-norm for FFN
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass of the transformer encoder layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            attention_mask: Optional attention mask
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Self-attention with pre-norm and residual
        residual = x
        x = self.norm1(x)
        x, _ = self.attention(x, x, x, attn_mask=attention_mask)
        x = self.dropout(x)
        x = residual + x
        
        # FFN with pre-norm and residual
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x
        
        return x


class SpatialTransformerEncoder(nn.Module):
    """
    Spatial Transformer Encoder for processing histology patch sequences.
    
    Processes sequences of patch embeddings with spatial positional encoding
    to capture dependencies between tissue regions.
    
    Args:
        embed_dim: Embedding dimension
        n_layers: Number of transformer layers
        n_heads: Number of attention heads per layer
        mlp_ratio: Ratio of MLP hidden dim to embed_dim
        dropout: Dropout probability
        attention_dropout: Dropout probability for attention
        use_sinusoidal_pe: Whether to use sinusoidal positional encoding
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        use_sinusoidal_pe: bool = True,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        
        # Optional sinusoidal positional encoding
        self.use_sinusoidal_pe = use_sinusoidal_pe
        if use_sinusoidal_pe:
            self.pos_encoding = SinusoidalPositionalEncoding(embed_dim)
        
        # Stack of transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                embed_dim=embed_dim,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attention_dropout=attention_dropout,
            )
            for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: Tensor,
        coordinates: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass of the spatial transformer encoder.
        
        Args:
            x: Input embeddings of shape (batch_size, seq_len, embed_dim)
            coordinates: Optional spatial coordinates (batch_size, seq_len, 2)
            attention_mask: Optional attention mask
            
        Returns:
            Encoded features of shape (batch_size, seq_len, embed_dim)
        """
        # Add sinusoidal positional encoding if coordinates provided
        if self.use_sinusoidal_pe and coordinates is not None:
            pos_embed = self.pos_encoding(coordinates)
            x = x + pos_embed
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        
        # Final normalization
        x = self.final_norm(x)
        
        return x
    
    def get_attention_maps(
        self,
        x: Tensor,
        coordinates: Optional[Tensor] = None,
    ) -> list:
        """
        Get attention maps from all layers for visualization.
        
        Args:
            x: Input embeddings
            coordinates: Optional spatial coordinates
            
        Returns:
            List of attention maps from each layer
        """
        attention_maps = []
        
        if self.use_sinusoidal_pe and coordinates is not None:
            pos_embed = self.pos_encoding(coordinates)
            x = x + pos_embed
        
        for layer in self.layers:
            # Get attention weights
            x_norm = layer.norm1(x)
            _, attn_weights = layer.attention(
                x_norm, x_norm, x_norm,
                need_weights=True,
                average_attn_weights=False,
            )
            attention_maps.append(attn_weights.detach())
            
            # Continue forward pass
            x = layer(x)
        
        return attention_maps
