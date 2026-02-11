"""
Inference utilities for HistoTx.

Provides a Predictor class for running inference on new histology images,
including whole-slide image (WSI) processing.
"""

import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from histotx.models.histotx_model import HistoTxModel
from histotx.data.preprocessing import (
    normalize_stain,
    extract_patches,
    create_tissue_mask,
)
from histotx.data.augmentation import numpy_to_tensor, ValidationTransform


@dataclass
class PredictionResult:
    """Container for prediction results."""
    
    expression: np.ndarray  # (n_spots, n_genes)
    coordinates: np.ndarray  # (n_spots, 2)
    gene_names: Optional[List[str]] = None
    
    # Cell predictions (optional)
    cell_density: Optional[np.ndarray] = None
    cell_types: Optional[np.ndarray] = None
    cell_centroids: Optional[np.ndarray] = None
    
    # Metadata
    patch_size: int = 224
    image_path: Optional[str] = None
    
    def to_anndata(self):
        """Convert to AnnData object."""
        try:
            import anndata as ad
            import pandas as pd
        except ImportError:
            raise ImportError("anndata and pandas are required for to_anndata()")
        
        # Create observation dataframe
        obs = pd.DataFrame({
            "x": self.coordinates[:, 0],
            "y": self.coordinates[:, 1],
        })
        
        if self.cell_density is not None:
            obs["cell_density"] = self.cell_density.flatten()
        
        # Create var dataframe
        var = pd.DataFrame(index=self.gene_names or [f"gene_{i}" for i in range(self.expression.shape[1])])
        
        # Create AnnData
        adata = ad.AnnData(
            X=self.expression,
            obs=obs,
            var=var,
        )
        
        # Add spatial coordinates
        adata.obsm["spatial"] = self.coordinates
        
        # Add cell type predictions
        if self.cell_types is not None:
            adata.obsm["cell_types"] = self.cell_types
        
        return adata
    
    def save(self, path: str):
        """Save predictions to file."""
        np.savez(
            path,
            expression=self.expression,
            coordinates=self.coordinates,
            gene_names=self.gene_names,
            cell_density=self.cell_density,
            cell_types=self.cell_types,
            cell_centroids=self.cell_centroids,
            patch_size=self.patch_size,
        )
    
    @classmethod
    def load(cls, path: str) -> "PredictionResult":
        """Load predictions from file."""
        data = np.load(path, allow_pickle=True)
        return cls(
            expression=data["expression"],
            coordinates=data["coordinates"],
            gene_names=data["gene_names"].tolist() if data["gene_names"] is not None else None,
            cell_density=data["cell_density"] if "cell_density" in data else None,
            cell_types=data["cell_types"] if "cell_types" in data else None,
            cell_centroids=data["cell_centroids"] if "cell_centroids" in data else None,
            patch_size=int(data["patch_size"]),
        )


class Predictor:
    """
    Predictor for running HistoTx inference on histology images.
    
    Handles:
    - Loading and preprocessing images
    - Tiling WSIs into patches
    - Running model inference
    - Aggregating and post-processing predictions
    
    Args:
        model: Trained HistoTx model (or path to checkpoint)
        device: Device to run on ("auto", "mps", "cuda", "cpu")
        batch_size: Batch size for inference
        stain_normalize: Whether to apply stain normalization
        gene_names: Optional list of gene names for output
    """
    
    def __init__(
        self,
        model: Union[HistoTxModel, str],
        device: str = "auto",
        batch_size: int = 32,
        stain_normalize: bool = True,
        gene_names: Optional[List[str]] = None,
    ):
        # Setup device
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        # Load model
        if isinstance(model, str):
            self.model = HistoTxModel.load(model, map_location=self.device)
        else:
            self.model = model
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.batch_size = batch_size
        self.stain_normalize = stain_normalize
        self.gene_names = gene_names
        
        # Transform for preprocessing
        self.transform = ValidationTransform(normalize=True)
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        coordinates: Optional[np.ndarray] = None,
        patch_size: int = 224,
        stride: Optional[int] = None,
        tissue_mask: bool = True,
    ) -> PredictionResult:
        """
        Run prediction on a histology image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            coordinates: Optional pre-defined spot coordinates.
                        If None, grid coordinates are generated.
            patch_size: Size of patches to extract
            stride: Stride for grid tiling (default: patch_size // 2)
            tissue_mask: Whether to filter out background regions
            
        Returns:
            PredictionResult with expression and cell predictions
        """
        # Load image
        if isinstance(image, str):
            if not PIL_AVAILABLE:
                raise ImportError("PIL is required to load images from path")
            image_array = np.array(Image.open(image).convert("RGB"))
            image_path = image
        elif isinstance(image, Image.Image):
            image_array = np.array(image.convert("RGB"))
            image_path = None
        else:
            image_array = image
            image_path = None
        
        # Generate coordinates if not provided
        if coordinates is None:
            coordinates = self._generate_grid_coordinates(
                image_array.shape[:2],
                patch_size,
                stride or patch_size // 2,
            )
        
        # Filter by tissue mask
        if tissue_mask:
            mask = create_tissue_mask(image_array)
            valid_coords = []
            for x, y in coordinates:
                # Check if center of patch is in tissue
                if 0 <= int(y) < mask.shape[0] and 0 <= int(x) < mask.shape[1]:
                    if mask[int(y), int(x)]:
                        valid_coords.append([x, y])
            coordinates = np.array(valid_coords) if valid_coords else coordinates
        
        # Extract patches
        patches = extract_patches(image_array, coordinates, patch_size)
        
        # Stain normalize
        if self.stain_normalize:
            patches = np.array([normalize_stain(p) for p in patches])
        
        # Run inference in batches
        all_expressions = []
        all_densities = []
        all_cell_types = []
        all_centroids = []
        
        n_patches = len(patches)
        iterator = range(0, n_patches, self.batch_size)
        if TQDM_AVAILABLE:
            iterator = tqdm(iterator, desc="Running inference")
        
        for i in iterator:
            batch_patches = patches[i:i + self.batch_size]
            batch_coords = coordinates[i:i + self.batch_size]
            
            # Convert to tensors - shape (N, 3, H, W)
            patches_list = [numpy_to_tensor(p) for p in batch_patches]
            patches_tensor = torch.stack(patches_list).to(self.device)  # (N, 3, H, W)
            
            # Apply ImageNet normalization manually
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            patches_tensor = (patches_tensor - mean) / std  # (N, 3, H, W)
            
            # Add batch dimension for model: (1, N, 3, H, W)
            patches_tensor = patches_tensor.unsqueeze(0)
            coords_tensor = torch.from_numpy(batch_coords).float().unsqueeze(0).to(self.device)
            
            # Forward pass
            outputs = self.model(patches_tensor, coords_tensor)
            
            # Collect outputs
            all_expressions.append(outputs["expression"].squeeze(0).cpu().numpy())
            
            if "density" in outputs:
                all_densities.append(outputs["density"].squeeze(0).cpu().numpy())
                all_cell_types.append(outputs["cell_types"].squeeze(0).cpu().numpy())
                all_centroids.append(outputs["centroids"].squeeze(0).cpu().numpy())
        
        # Concatenate results
        expression = np.concatenate(all_expressions, axis=0)
        
        cell_density = None
        cell_types = None
        cell_centroids = None
        
        if all_densities:
            cell_density = np.concatenate(all_densities, axis=0)
            cell_types = np.concatenate(all_cell_types, axis=0)
            cell_centroids = np.concatenate(all_centroids, axis=0)
        
        return PredictionResult(
            expression=expression,
            coordinates=coordinates,
            gene_names=self.gene_names,
            cell_density=cell_density,
            cell_types=cell_types,
            cell_centroids=cell_centroids,
            patch_size=patch_size,
            image_path=image_path,
        )
    
    def _generate_grid_coordinates(
        self,
        image_shape: Tuple[int, int],
        patch_size: int,
        stride: int,
    ) -> np.ndarray:
        """Generate grid coordinates for tiling."""
        h, w = image_shape
        half_patch = patch_size // 2
        
        # Generate grid
        x_coords = np.arange(half_patch, w - half_patch, stride)
        y_coords = np.arange(half_patch, h - half_patch, stride)
        
        # Create coordinate pairs
        xx, yy = np.meshgrid(x_coords, y_coords)
        coordinates = np.column_stack([xx.ravel(), yy.ravel()])
        
        return coordinates
    
    def predict_wsi(
        self,
        wsi_path: str,
        level: int = 0,
        patch_size: int = 224,
        stride: Optional[int] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> PredictionResult:
        """
        Run prediction on a whole-slide image (WSI).
        
        Supports large images by processing in tiles.
        
        Args:
            wsi_path: Path to WSI file
            level: Pyramid level to read (0 = highest resolution)
            patch_size: Size of patches
            stride: Stride for tiling
            region: Optional (x, y, width, height) to process
            
        Returns:
            PredictionResult
        """
        # Try to use OpenSlide for WSI reading
        try:
            import openslide
            slide = openslide.OpenSlide(wsi_path)
            
            if region is not None:
                x, y, w, h = region
            else:
                w, h = slide.level_dimensions[level]
                x, y = 0, 0
            
            # Read region
            image = slide.read_region((x, y), level, (w, h))
            image = np.array(image.convert("RGB"))
            slide.close()
            
        except ImportError:
            # Fall back to PIL for regular images
            if not PIL_AVAILABLE:
                raise ImportError("PIL or OpenSlide is required to load images")
            
            image = Image.open(wsi_path).convert("RGB")
            if region is not None:
                x, y, w, h = region
                image = image.crop((x, y, x + w, y + h))
            image = np.array(image)
        
        # Run prediction
        result = self.predict(
            image,
            patch_size=patch_size,
            stride=stride,
        )
        
        # Adjust coordinates for region offset
        if region is not None:
            result.coordinates[:, 0] += region[0]
            result.coordinates[:, 1] += region[1]
        
        result.image_path = wsi_path
        return result
    
    def visualize_prediction(
        self,
        result: PredictionResult,
        image: Optional[np.ndarray] = None,
        gene_idx: int = 0,
        figsize: Tuple[int, int] = (12, 8),
        cmap: str = "viridis",
    ):
        """
        Visualize predictions overlaid on the image.
        
        Args:
            result: Prediction result
            image: Optional image to overlay on
            gene_idx: Index of gene to visualize
            figsize: Figure size
            cmap: Colormap for expression values
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for visualization")
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Load image if path provided
        if image is None and result.image_path is not None:
            image = np.array(Image.open(result.image_path).convert("RGB"))
        
        # Plot image with expression overlay
        if image is not None:
            axes[0].imshow(image)
        
        scatter = axes[0].scatter(
            result.coordinates[:, 0],
            result.coordinates[:, 1],
            c=result.expression[:, gene_idx],
            cmap=cmap,
            s=20,
            alpha=0.7,
        )
        plt.colorbar(scatter, ax=axes[0])
        
        gene_name = result.gene_names[gene_idx] if result.gene_names else f"Gene {gene_idx}"
        axes[0].set_title(f"Expression: {gene_name}")
        axes[0].axis("off")
        
        # Plot cell density if available
        if result.cell_density is not None:
            if image is not None:
                axes[1].imshow(image)
            
            scatter2 = axes[1].scatter(
                result.coordinates[:, 0],
                result.coordinates[:, 1],
                c=result.cell_density.flatten(),
                cmap="hot",
                s=20,
                alpha=0.7,
            )
            plt.colorbar(scatter2, ax=axes[1])
            axes[1].set_title("Cell Density")
            axes[1].axis("off")
        
        plt.tight_layout()
        return fig
