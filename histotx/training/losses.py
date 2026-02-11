"""
Loss functions for HistoTx training.

Includes losses for gene expression prediction, cell localization,
and spatial consistency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, Optional


class ExpressionLoss(nn.Module):
    """
    Loss function for gene expression prediction.
    
    Combines MSE loss with Pearson correlation loss for better
    gene expression prediction. Optionally includes gene-weighted loss.
    
    Args:
        mse_weight: Weight for MSE component
        pearson_weight: Weight for Pearson correlation component
        gene_weights: Optional per-gene weights
    """
    
    def __init__(
        self,
        mse_weight: float = 1.0,
        pearson_weight: float = 0.5,
        gene_weights: Optional[Tensor] = None,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.pearson_weight = pearson_weight
        
        if gene_weights is not None:
            self.register_buffer("gene_weights", gene_weights)
        else:
            self.gene_weights = None
    
    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Compute expression loss.
        
        Args:
            pred: Predicted expression (batch_size, n_spots, n_genes)
            target: Target expression (batch_size, n_spots, n_genes)
            mask: Optional mask for valid spots (batch_size, n_spots)
            
        Returns:
            Dictionary with total loss and components
        """
        if mask is not None:
            # Expand mask for genes dimension
            mask = mask.unsqueeze(-1).expand_as(pred)
            pred = pred * mask
            target = target * mask
            n_valid = mask.sum() + 1e-8
        else:
            n_valid = pred.numel()
        
        # MSE loss
        mse = F.mse_loss(pred, target, reduction='none')
        if self.gene_weights is not None:
            mse = mse * self.gene_weights.view(1, 1, -1)
        mse_loss = mse.sum() / n_valid
        
        # Pearson correlation loss (1 - correlation)
        # Compute per-gene correlation across spots
        pred_flat = pred.view(-1, pred.shape[-1])  # (B*N, G)
        target_flat = target.view(-1, target.shape[-1])
        
        # Center the data
        pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
        target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
        
        # Compute correlation
        pred_std = pred_centered.std(dim=0) + 1e-8
        target_std = target_centered.std(dim=0) + 1e-8
        
        correlation = (pred_centered * target_centered).mean(dim=0) / (pred_std * target_std)
        pearson_loss = (1 - correlation).mean()
        
        # Combined loss
        total_loss = self.mse_weight * mse_loss + self.pearson_weight * pearson_loss
        
        return {
            "total": total_loss,
            "mse": mse_loss,
            "pearson": pearson_loss,
            "correlation": correlation.mean(),
        }


class CellLocationLoss(nn.Module):
    """
    Loss function for cell localization prediction.
    
    Combines:
    - Density prediction loss (MSE or Poisson NLL)
    - Cell type proportion loss (cross-entropy)
    - Centroid regression loss (L1)
    - Presence prediction loss (binary cross-entropy)
    
    Args:
        density_weight: Weight for density loss
        cell_type_weight: Weight for cell type loss
        centroid_weight: Weight for centroid loss
        presence_weight: Weight for presence loss
    """
    
    def __init__(
        self,
        density_weight: float = 1.0,
        cell_type_weight: float = 0.5,
        centroid_weight: float = 0.5,
        presence_weight: float = 0.5,
    ):
        super().__init__()
        self.density_weight = density_weight
        self.cell_type_weight = cell_type_weight
        self.centroid_weight = centroid_weight
        self.presence_weight = presence_weight
    
    def forward(
        self,
        pred_density: Tensor,
        pred_cell_types: Tensor,
        pred_centroids: Tensor,
        pred_presence: Tensor,
        target_density: Optional[Tensor] = None,
        target_cell_types: Optional[Tensor] = None,
        target_centroids: Optional[Tensor] = None,
        target_presence: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Compute cell location loss.
        
        Args:
            pred_*: Predicted values
            target_*: Target values (optional, loss is 0 if not provided)
            mask: Optional mask for valid spots
            
        Returns:
            Dictionary with total loss and components
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=pred_density.device)
        
        # Density loss
        if target_density is not None:
            density_loss = F.mse_loss(pred_density, target_density)
            losses["density"] = density_loss
            total_loss = total_loss + self.density_weight * density_loss
        
        # Cell type loss
        if target_cell_types is not None:
            # KL divergence for probability distributions
            cell_type_loss = F.kl_div(
                pred_cell_types.log(),
                target_cell_types,
                reduction='batchmean',
            )
            losses["cell_types"] = cell_type_loss
            total_loss = total_loss + self.cell_type_weight * cell_type_loss
        
        # Centroid loss
        if target_centroids is not None and target_presence is not None:
            # Only compute for cells that exist
            presence_mask = target_presence > 0.5
            if presence_mask.sum() > 0:
                centroid_loss = F.l1_loss(
                    pred_centroids[presence_mask],
                    target_centroids[presence_mask],
                )
            else:
                centroid_loss = torch.tensor(0.0, device=pred_density.device)
            losses["centroids"] = centroid_loss
            total_loss = total_loss + self.centroid_weight * centroid_loss
        
        # Presence loss
        if target_presence is not None:
            presence_loss = F.binary_cross_entropy(
                pred_presence,
                target_presence,
            )
            losses["presence"] = presence_loss
            total_loss = total_loss + self.presence_weight * presence_loss
        
        losses["total"] = total_loss
        return losses


class CombinedLoss(nn.Module):
    """
    Combined loss for training HistoTx with both tasks.
    
    Args:
        expression_weight: Weight for expression loss
        cell_weight: Weight for cell location loss
        expression_loss_kwargs: Arguments for ExpressionLoss
        cell_loss_kwargs: Arguments for CellLocationLoss
    """
    
    def __init__(
        self,
        expression_weight: float = 1.0,
        cell_weight: float = 0.5,
        **kwargs,
    ):
        super().__init__()
        self.expression_weight = expression_weight
        self.cell_weight = cell_weight
        
        self.expression_loss = ExpressionLoss(
            mse_weight=kwargs.get("mse_weight", 1.0),
            pearson_weight=kwargs.get("pearson_weight", 0.5),
        )
        
        self.cell_loss = CellLocationLoss(
            density_weight=kwargs.get("density_weight", 1.0),
            cell_type_weight=kwargs.get("cell_type_weight", 0.5),
            centroid_weight=kwargs.get("centroid_weight", 0.5),
            presence_weight=kwargs.get("presence_weight", 0.5),
        )
    
    def forward(
        self,
        outputs: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Compute combined loss.
        
        Args:
            outputs: Model outputs dictionary
            targets: Target values dictionary
            mask: Optional mask for valid spots
            
        Returns:
            Dictionary with all loss components
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=outputs["expression"].device)
        
        # Expression loss
        expr_losses = self.expression_loss(
            outputs["expression"],
            targets["expression"],
            mask=mask,
        )
        losses["expr_total"] = expr_losses["total"]
        losses["expr_mse"] = expr_losses["mse"]
        losses["expr_pearson"] = expr_losses["pearson"]
        losses["expr_correlation"] = expr_losses["correlation"]
        total_loss = total_loss + self.expression_weight * expr_losses["total"]
        
        # Cell location loss (if targets provided)
        if "density" in targets and "density" in outputs:
            cell_losses = self.cell_loss(
                outputs["density"],
                outputs["cell_types"],
                outputs["centroids"],
                outputs["presence"],
                target_density=targets.get("density"),
                target_cell_types=targets.get("cell_types"),
                target_centroids=targets.get("centroids"),
                target_presence=targets.get("presence"),
                mask=mask,
            )
            for k, v in cell_losses.items():
                losses[f"cell_{k}"] = v
            total_loss = total_loss + self.cell_weight * cell_losses["total"]
        
        losses["total"] = total_loss
        return losses


class SpatialConsistencyLoss(nn.Module):
    """
    Spatial consistency regularization loss.
    
    Encourages predictions to be spatially smooth, penalizing
    large differences between neighboring spots.
    
    Args:
        temperature: Temperature for computing neighbor weights
        n_neighbors: Number of nearest neighbors to consider
    """
    
    def __init__(
        self,
        temperature: float = 1.0,
        n_neighbors: int = 6,
    ):
        super().__init__()
        self.temperature = temperature
        self.n_neighbors = n_neighbors
    
    def forward(
        self,
        expression: Tensor,
        coordinates: Tensor,
    ) -> Tensor:
        """
        Compute spatial consistency loss.
        
        Args:
            expression: Predicted expression (batch_size, n_spots, n_genes)
            coordinates: Spot coordinates (batch_size, n_spots, 2)
            
        Returns:
            Spatial consistency loss
        """
        batch_size, n_spots, n_genes = expression.shape
        
        # Compute pairwise distances
        # (B, N, N)
        dist = torch.cdist(coordinates, coordinates)
        
        # Get nearest neighbors (excluding self)
        dist = dist + torch.eye(n_spots, device=dist.device).unsqueeze(0) * 1e10
        _, neighbor_idx = dist.topk(self.n_neighbors, dim=-1, largest=False)
        
        # Compute expression differences to neighbors
        total_loss = torch.tensor(0.0, device=expression.device)
        
        for b in range(batch_size):
            for i in range(n_spots):
                neighbors = neighbor_idx[b, i]
                expr_i = expression[b, i]  # (n_genes,)
                expr_neighbors = expression[b, neighbors]  # (k, n_genes)
                
                # Weight by distance
                d = dist[b, i, neighbors]
                weights = F.softmax(-d / self.temperature, dim=0)
                
                # Weighted MSE to neighbors
                diff = (expr_i.unsqueeze(0) - expr_neighbors) ** 2
                weighted_diff = (diff * weights.unsqueeze(-1)).sum(dim=0).mean()
                total_loss = total_loss + weighted_diff
        
        return total_loss / (batch_size * n_spots)
