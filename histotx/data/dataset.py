"""
Dataset classes for loading HEST-1k spatial transcriptomics data.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Union, Callable
from pathlib import Path
import json

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import anndata as ad
    ANNDATA_AVAILABLE = True
except ImportError:
    ANNDATA_AVAILABLE = False

try:
    import scanpy as sc
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

from histotx.data.preprocessing import (
    normalize_stain,
    extract_patches,
    preprocess_expression,
    compute_highly_variable_genes,
)
from histotx.data.augmentation import (
    HistologyAugmentation,
    ValidationTransform,
    numpy_to_tensor,
)


class HESTDataset(Dataset):
    """
    Dataset for loading HEST-1k spatial transcriptomics data.
    
    Loads paired histology patches and gene expression data from the HEST-1k
    dataset. Supports filtering by organ, species, and sample type.
    
    Args:
        data_dir: Path to HEST data directory
        split: Dataset split ("train", "val", "test")
        n_genes: Number of highly variable genes to use
        patch_size: Size of extracted patches
        transform: Optional transform to apply to patches
        stain_normalize: Whether to apply stain normalization
        organs: List of organs to include (None for all)
        species: Species to include ("human", "mouse", or None for all)
        max_spots_per_sample: Maximum spots to use per sample (for memory)
        cache_patches: Whether to cache patches in memory
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        n_genes: int = 1000,
        patch_size: int = 224,
        transform: Optional[Callable] = None,
        stain_normalize: bool = True,
        organs: Optional[List[str]] = None,
        species: Optional[str] = None,
        max_spots_per_sample: Optional[int] = None,
        cache_patches: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.n_genes = n_genes
        self.patch_size = patch_size
        self.transform = transform
        self.stain_normalize = stain_normalize
        self.organs = organs
        self.species = species
        self.max_spots_per_sample = max_spots_per_sample
        self.cache_patches = cache_patches
        
        # Load sample metadata
        self.samples = self._load_sample_list()
        
        # Gene selection (computed from first sample or loaded from file)
        self.gene_indices = None
        self.gene_names = None
        
        # Cache
        self._patch_cache: Dict[str, torch.Tensor] = {}
        
        # Set default transform based on split
        if self.transform is None:
            if split == "train":
                self.transform = HistologyAugmentation()
            else:
                self.transform = ValidationTransform()
    
    def _load_sample_list(self) -> List[Dict]:
        """Load list of samples matching filter criteria."""
        samples = []
        
        # Check for metadata file (JSON format)
        metadata_file = self.data_dir / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, "r") as f:
                all_samples = json.load(f)
        else:
            # Check for HEST-1k CSV metadata file
            all_samples = self._load_hest_csv_metadata()
            if not all_samples:
                # Discover samples from directory structure
                all_samples = self._discover_samples()
        
        # Filter by split
        for sample in all_samples:
            if sample.get("split", "train") != self.split:
                continue
            
            # Filter by organ
            if self.organs is not None:
                if sample.get("organ") not in self.organs:
                    continue
            
            # Filter by species
            if self.species is not None:
                if sample.get("species", "human").lower() != self.species.lower():
                    continue
            
            samples.append(sample)
        
        return samples
    
    def _load_hest_csv_metadata(self) -> List[Dict]:
        """Load metadata from HEST-1k CSV file."""
        if not PANDAS_AVAILABLE:
            return []
        
        # Look for HEST metadata CSV files
        csv_patterns = ["HEST_v*.csv", "hest_*.csv", "metadata.csv"]
        csv_file = None
        for pattern in csv_patterns:
            matches = list(self.data_dir.glob(pattern))
            if matches:
                # Use the most recent version
                csv_file = sorted(matches)[-1]
                break
        
        if csv_file is None:
            return []
        
        samples = []
        meta_df = pd.read_csv(csv_file)
        
        # Check which samples actually exist in the st/ directory
        st_dir = self.data_dir / "st"
        
        for _, row in meta_df.iterrows():
            sample_id = row.get("id", row.get("sample_id", ""))
            if not sample_id:
                continue
            
            # Check if the h5ad file exists
            adata_path = st_dir / f"{sample_id}.h5ad"
            if not adata_path.exists():
                continue
            
            # Build sample dict
            sample = {
                "id": sample_id,
                "adata_path": str(adata_path),
                "patches_h5_path": str(self.data_dir / "patches" / f"{sample_id}.h5"),
                "wsi_path": str(self.data_dir / "wsis" / f"{sample_id}.tif"),
                "split": "train",  # Default split, can be overridden
            }
            
            # Add metadata fields if present
            if "organ" in row:
                sample["organ"] = row["organ"]
            if "species" in row:
                sample["species"] = row["species"]
            if "oncotree_code" in row:
                sample["oncotree_code"] = row["oncotree_code"]
            if "technology" in row:
                sample["technology"] = row["technology"]
            
            samples.append(sample)
        
        # Create train/val/test splits if not specified
        # Default: 80% train, 10% val, 10% test
        if samples:
            np.random.seed(42)  # For reproducibility
            n_samples = len(samples)
            indices = np.random.permutation(n_samples)
            
            n_train = int(0.8 * n_samples)
            n_val = int(0.1 * n_samples)
            
            for i, idx in enumerate(indices):
                if i < n_train:
                    samples[idx]["split"] = "train"
                elif i < n_train + n_val:
                    samples[idx]["split"] = "val"
                else:
                    samples[idx]["split"] = "test"
        
        return samples
    
    def _discover_samples(self) -> List[Dict]:
        """Discover samples from directory structure."""
        samples = []
        seen_ids = set()
        
        # Check for HEST-1k structure with st/ subdirectory (highest priority)
        st_dir = self.data_dir / "st"
        if st_dir.exists():
            for path in st_dir.glob("*.h5ad"):
                sample_id = path.stem
                if sample_id in seen_ids:
                    continue
                seen_ids.add(sample_id)
                
                samples.append({
                    "id": sample_id,
                    "adata_path": str(path),
                    "patches_h5_path": str(self.data_dir / "patches" / f"{sample_id}.h5"),
                    "wsi_path": str(self.data_dir / "wsis" / f"{sample_id}.tif"),
                    "split": "train",
                })
        
        # Look for .h5ad files in root or subdirectories
        for path in self.data_dir.glob("**/*.h5ad"):
            sample_id = path.stem
            if sample_id in seen_ids:
                continue
            # Skip if in st/ directory (already handled above)
            if "st" in path.parts:
                continue
            seen_ids.add(sample_id)
            
            samples.append({
                "id": sample_id,
                "adata_path": str(path),
                "split": "train",
            })
        
        # Also check for per-sample directory structure
        for sample_dir in self.data_dir.iterdir():
            if sample_dir.is_dir() and sample_dir.name not in ["st", "patches", "wsis", "metadata", "thumbnails"]:
                sample_id = sample_dir.name
                if sample_id in seen_ids:
                    continue
                
                adata_path = sample_dir / "adata.h5ad"
                wsi_path = sample_dir / "wsi.tif"
                
                if adata_path.exists():
                    seen_ids.add(sample_id)
                    samples.append({
                        "id": sample_id,
                        "adata_path": str(adata_path),
                        "wsi_path": str(wsi_path) if wsi_path.exists() else None,
                        "split": "train",
                    })
        
        # Create train/val/test splits
        if samples:
            np.random.seed(42)
            n_samples = len(samples)
            indices = np.random.permutation(n_samples)
            
            n_train = int(0.8 * n_samples)
            n_val = int(0.1 * n_samples)
            
            for i, idx in enumerate(indices):
                if i < n_train:
                    samples[idx]["split"] = "train"
                elif i < n_train + n_val:
                    samples[idx]["split"] = "val"
                else:
                    samples[idx]["split"] = "test"
        
        return samples
    
    def _load_sample(self, sample: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load patches, expression, and coordinates for a sample.
        
        Returns:
            Tuple of (patches, expression, coordinates)
        """
        if not ANNDATA_AVAILABLE:
            raise ImportError("anndata is required to load HEST data")
        
        # Load AnnData object
        adata = ad.read_h5ad(sample["adata_path"])
        
        # Get barcodes for matching with patch files
        barcodes = adata.obs_names.tolist() if hasattr(adata, 'obs_names') else None
        
        # Get expression matrix
        if hasattr(adata.X, 'toarray'):
            expression = adata.X.toarray()
        else:
            expression = np.array(adata.X)
        
        # Get spatial coordinates
        if "spatial" in adata.obsm:
            coordinates = adata.obsm["spatial"]
        elif "X_spatial" in adata.obsm:
            coordinates = adata.obsm["X_spatial"]
        else:
            # Try to get from obs
            if "x" in adata.obs.columns and "y" in adata.obs.columns:
                coordinates = np.column_stack([
                    adata.obs["x"].values,
                    adata.obs["y"].values,
                ])
            elif "array_row" in adata.obs.columns and "array_col" in adata.obs.columns:
                # Visium-style coordinates
                coordinates = np.column_stack([
                    adata.obs["array_col"].values,
                    adata.obs["array_row"].values,
                ])
            else:
                coordinates = np.column_stack([
                    np.arange(len(adata)),
                    np.arange(len(adata)),
                ])
        
        # Ensure coordinates is a numpy array
        if hasattr(coordinates, 'values'):
            coordinates = coordinates.values
        coordinates = np.array(coordinates, dtype=np.float32)
        
        # Select highly variable genes
        if self.gene_indices is None:
            # Make sure we don't request more genes than available
            n_genes_available = expression.shape[1]
            n_genes_to_select = min(self.n_genes, n_genes_available)
            
            self.gene_indices = compute_highly_variable_genes(
                np.log1p(expression),
                n_top=n_genes_to_select,
            )
            if hasattr(adata, 'var_names'):
                self.gene_names = adata.var_names[self.gene_indices].tolist()
        
        # Select genes (handle case where gene_indices might be out of bounds for this sample)
        valid_indices = self.gene_indices[self.gene_indices < expression.shape[1]]
        if len(valid_indices) < len(self.gene_indices):
            # Pad expression to match expected dimensions
            selected_expr = expression[:, valid_indices]
            pad_width = len(self.gene_indices) - len(valid_indices)
            expression = np.pad(selected_expr, ((0, 0), (0, pad_width)), mode='constant')
        else:
            expression = expression[:, self.gene_indices]
        
        # Preprocess expression
        expression, _ = preprocess_expression(
            expression,
            log_transform=True,
            normalize=True,
            top_genes=None,  # Already selected
        )
        
        # Load patches (pass barcodes for matching with h5 files)
        patches = self._load_patches(sample, coordinates, barcodes)
        
        # Ensure patches and expression have same number of spots
        n_available = min(len(patches), len(expression), len(coordinates))
        if n_available < len(expression):
            patches = patches[:n_available]
            expression = expression[:n_available]
            coordinates = coordinates[:n_available]
        
        # Limit spots if specified
        if self.max_spots_per_sample is not None:
            n_spots = min(n_available, self.max_spots_per_sample)
            indices = np.random.choice(n_available, n_spots, replace=False)
            patches = patches[indices]
            expression = expression[indices]
            coordinates = coordinates[indices]
        
        return patches, expression, coordinates
    
    def _load_patches(
        self,
        sample: Dict,
        coordinates: np.ndarray,
        barcodes: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Load or extract patches for a sample."""
        sample_id = sample["id"]
        
        # Check cache
        if self.cache_patches and sample_id in self._patch_cache:
            return self._patch_cache[sample_id]
        
        patches = None
        
        # Priority 1: Check for HEST-1k style HDF5 patches
        h5_path = sample.get("patches_h5_path")
        if h5_path and os.path.exists(h5_path):
            patches = self._load_h5_patches(h5_path, barcodes, len(coordinates))
        
        # Priority 2: Check for pre-extracted .npy patches
        if patches is None:
            patches_path = self.data_dir / sample_id / "patches.npy"
            if patches_path.exists():
                patches = np.load(patches_path)
        
        # Priority 3: Extract from WSI
        if patches is None:
            wsi_path = sample.get("wsi_path")
            if wsi_path and os.path.exists(wsi_path):
                if PIL_AVAILABLE:
                    wsi = np.array(Image.open(wsi_path))
                    patches = extract_patches(
                        wsi,
                        coordinates,
                        patch_size=self.patch_size,
                    )
                else:
                    raise ImportError("PIL is required to load WSI images")
        
        # Priority 4: Try loading individual patch files
        if patches is None:
            patches = self._load_individual_patches(sample, len(coordinates))
        
        # Resize patches if needed
        if patches is not None and patches.shape[1] != self.patch_size:
            if PIL_AVAILABLE:
                resized = []
                for p in patches:
                    img = Image.fromarray(p)
                    img = img.resize((self.patch_size, self.patch_size))
                    resized.append(np.array(img))
                patches = np.array(resized)
        
        # Stain normalize
        if self.stain_normalize and patches is not None:
            patches = np.array([normalize_stain(p) for p in patches])
        
        # Cache if enabled
        if self.cache_patches and patches is not None:
            self._patch_cache[sample_id] = patches
        
        return patches
    
    def _load_h5_patches(
        self,
        h5_path: str,
        barcodes: Optional[List[str]] = None,
        n_spots: int = 0,
    ) -> Optional[np.ndarray]:
        """
        Load patches from HEST-1k style HDF5 file.
        
        HEST-1k stores patches in HDF5 format with the following structure:
        - 'imgs': (n_patches, height, width, 3) array of patch images
        - 'barcodes': list of barcodes matching each patch
        - 'coords': (n_patches, 2) array of coordinates
        """
        if not H5PY_AVAILABLE:
            return None
        
        if not os.path.exists(h5_path):
            return None
        
        try:
            with h5py.File(h5_path, 'r') as f:
                # Check available keys
                keys = list(f.keys())
                
                # Try different possible key names for image data
                img_key = None
                for key in ['imgs', 'patches', 'images', 'img']:
                    if key in keys:
                        img_key = key
                        break
                
                if img_key is None:
                    # If no standard key, try the first key that looks like image data
                    for key in keys:
                        if len(f[key].shape) == 4:  # (n, h, w, c)
                            img_key = key
                            break
                
                if img_key is None:
                    return None
                
                patches = f[img_key][:]
                
                # If barcodes provided, try to match them
                if barcodes is not None and 'barcodes' in f:
                    h5_barcodes = [b.decode('utf-8') if isinstance(b, bytes) else b 
                                   for b in f['barcodes'][:]]
                    
                    # Create barcode to index mapping
                    barcode_to_idx = {bc: i for i, bc in enumerate(h5_barcodes)}
                    
                    # Reorder patches to match input barcodes
                    ordered_patches = []
                    for bc in barcodes:
                        if bc in barcode_to_idx:
                            ordered_patches.append(patches[barcode_to_idx[bc]])
                        else:
                            # Placeholder for missing barcode
                            h, w = patches.shape[1:3]
                            ordered_patches.append(np.zeros((h, w, 3), dtype=np.uint8))
                    patches = np.array(ordered_patches)
                
                return patches
                
        except Exception as e:
            print(f"Warning: Failed to load patches from {h5_path}: {e}")
            return None
    
    def _load_individual_patches(
        self,
        sample: Dict,
        n_spots: int,
    ) -> np.ndarray:
        """Load individual patch files."""
        sample_dir = self.data_dir / sample["id"] / "patches"
        
        if not sample_dir.exists():
            # Return placeholder patches
            return np.zeros((n_spots, self.patch_size, self.patch_size, 3), dtype=np.uint8)
        
        patches = []
        for i in range(n_spots):
            patch_path = sample_dir / f"{i}.png"
            if patch_path.exists() and PIL_AVAILABLE:
                patch = np.array(Image.open(patch_path).resize(
                    (self.patch_size, self.patch_size)
                ))
                patches.append(patch)
            else:
                patches.append(np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8))
        
        return np.array(patches)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample.
        
        Returns:
            Dictionary containing:
            - patches: (n_spots, 3, H, W) tensor
            - expression: (n_spots, n_genes) tensor
            - coordinates: (n_spots, 2) tensor
            - sample_id: Sample identifier
        """
        sample = self.samples[idx]
        patches, expression, coordinates = self._load_sample(sample)
        
        # Convert to tensors
        patches_tensor = torch.stack([
            numpy_to_tensor(p) for p in patches
        ])
        expression_tensor = torch.from_numpy(expression).float()
        coordinates_tensor = torch.from_numpy(coordinates).float()
        
        # Apply transform
        if self.transform is not None:
            patches_tensor, coordinates_tensor = self.transform(
                patches_tensor,
                coordinates_tensor,
            )
            if coordinates_tensor is None:
                coordinates_tensor = torch.from_numpy(coordinates).float()
        
        return {
            "patches": patches_tensor,
            "expression": expression_tensor,
            "coordinates": coordinates_tensor,
            "sample_id": sample["id"],
        }


class SyntheticHESTDataset(Dataset):
    """
    Synthetic dataset for testing without real data.
    
    Generates random patches and expression values for model development
    and debugging.
    
    Args:
        n_samples: Number of samples
        n_spots_per_sample: Number of spots per sample
        n_genes: Number of genes
        patch_size: Patch size
        image_size: Size of synthetic tissue image
    """
    
    def __init__(
        self,
        n_samples: int = 100,
        n_spots_per_sample: int = 100,
        n_genes: int = 1000,
        patch_size: int = 224,
        image_size: int = 2000,
    ):
        self.n_samples = n_samples
        self.n_spots_per_sample = n_spots_per_sample
        self.n_genes = n_genes
        self.patch_size = patch_size
        self.image_size = image_size
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate synthetic sample."""
        # Random coordinates on grid - ensure we get exactly n_spots_per_sample
        grid_size = int(np.ceil(np.sqrt(self.n_spots_per_sample)))
        x = np.linspace(100, self.image_size - 100, grid_size)
        y = np.linspace(100, self.image_size - 100, grid_size)
        xx, yy = np.meshgrid(x, y)
        coordinates = np.column_stack([xx.ravel(), yy.ravel()])
        
        # Ensure we have exactly n_spots_per_sample coordinates
        if len(coordinates) < self.n_spots_per_sample:
            # Pad with random coordinates if grid is too small
            extra = self.n_spots_per_sample - len(coordinates)
            extra_coords = np.random.uniform(
                100, self.image_size - 100, 
                (extra, 2)
            )
            coordinates = np.vstack([coordinates, extra_coords])
        coordinates = coordinates[:self.n_spots_per_sample]
        
        # Add some noise
        coordinates += np.random.randn(*coordinates.shape) * 10
        
        # Random patches (simulating H&E colors)
        patches = np.random.randint(
            150, 255,
            (self.n_spots_per_sample, self.patch_size, self.patch_size, 3),
            dtype=np.uint8,
        )
        # Add some pink/purple tint
        patches[:, :, :, 0] = np.clip(patches[:, :, :, 0] + 20, 0, 255)
        patches[:, :, :, 2] = np.clip(patches[:, :, :, 2] + 30, 0, 255)
        
        # Random expression (log-normal distribution)
        expression = np.exp(np.random.randn(self.n_spots_per_sample, self.n_genes) * 0.5)
        
        # Convert to tensors
        patches_tensor = torch.stack([numpy_to_tensor(p) for p in patches])
        expression_tensor = torch.from_numpy(expression).float()
        coordinates_tensor = torch.from_numpy(coordinates).float()
        
        return {
            "patches": patches_tensor,
            "expression": expression_tensor,
            "coordinates": coordinates_tensor,
            "sample_id": f"synthetic_{idx}",
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a DataLoader with appropriate settings.
    
    Note: batch_size=1 is recommended since each sample contains
    variable number of spots.
    
    Args:
        dataset: Dataset to load from
        batch_size: Batch size (default 1)
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory (for GPU)
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_fn if batch_size > 1 else None,
    )


def _collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching samples with variable spots.
    
    Pads samples to have the same number of spots.
    """
    max_spots = max(b["patches"].shape[0] for b in batch)
    
    padded_patches = []
    padded_expression = []
    padded_coordinates = []
    masks = []
    sample_ids = []
    
    for b in batch:
        n_spots = b["patches"].shape[0]
        pad_size = max_spots - n_spots
        
        # Pad patches
        if pad_size > 0:
            patch_pad = torch.zeros(pad_size, *b["patches"].shape[1:])
            padded_patches.append(torch.cat([b["patches"], patch_pad]))
        else:
            padded_patches.append(b["patches"])
        
        # Pad expression
        if pad_size > 0:
            expr_pad = torch.zeros(pad_size, b["expression"].shape[1])
            padded_expression.append(torch.cat([b["expression"], expr_pad]))
        else:
            padded_expression.append(b["expression"])
        
        # Pad coordinates
        if pad_size > 0:
            coord_pad = torch.zeros(pad_size, 2)
            padded_coordinates.append(torch.cat([b["coordinates"], coord_pad]))
        else:
            padded_coordinates.append(b["coordinates"])
        
        # Create mask
        mask = torch.zeros(max_spots, dtype=torch.bool)
        mask[:n_spots] = True
        masks.append(mask)
        
        sample_ids.append(b["sample_id"])
    
    return {
        "patches": torch.stack(padded_patches),
        "expression": torch.stack(padded_expression),
        "coordinates": torch.stack(padded_coordinates),
        "mask": torch.stack(masks),
        "sample_ids": sample_ids,
    }


def verify_hest_data(data_dir: str) -> Dict[str, any]:
    """
    Verify HEST-1k data download and return summary information.
    
    Args:
        data_dir: Path to HEST data directory
        
    Returns:
        Dictionary with verification results
    """
    data_dir = Path(data_dir)
    
    results = {
        "valid": False,
        "structure": None,
        "n_samples": 0,
        "has_patches": False,
        "has_wsis": False,
        "has_metadata_csv": False,
        "sample_ids": [],
        "issues": [],
    }
    
    if not data_dir.exists():
        results["issues"].append(f"Data directory does not exist: {data_dir}")
        return results
    
    # Check for HEST-1k structure
    st_dir = data_dir / "st"
    patches_dir = data_dir / "patches"
    wsis_dir = data_dir / "wsis"
    
    if st_dir.exists():
        results["structure"] = "hest-1k"
        h5ad_files = list(st_dir.glob("*.h5ad"))
        results["n_samples"] = len(h5ad_files)
        results["sample_ids"] = [f.stem for f in h5ad_files]
        
        if patches_dir.exists():
            h5_files = list(patches_dir.glob("*.h5"))
            results["has_patches"] = len(h5_files) > 0
            results["n_patch_files"] = len(h5_files)
        
        if wsis_dir.exists():
            wsi_files = list(wsis_dir.glob("*.tif")) + list(wsis_dir.glob("*.tiff"))
            results["has_wsis"] = len(wsi_files) > 0
            results["n_wsi_files"] = len(wsi_files)
    else:
        # Check for other structures
        h5ad_files = list(data_dir.glob("**/*.h5ad"))
        if h5ad_files:
            results["structure"] = "flat"
            results["n_samples"] = len(h5ad_files)
            results["sample_ids"] = [f.stem for f in h5ad_files]
    
    # Check for metadata CSV
    csv_files = list(data_dir.glob("HEST_v*.csv")) + list(data_dir.glob("hest_*.csv"))
    if csv_files:
        results["has_metadata_csv"] = True
        results["metadata_csv"] = str(csv_files[0])
    
    # Validate
    if results["n_samples"] > 0:
        results["valid"] = True
        
        # Check for potential issues
        if results["structure"] == "hest-1k":
            if not results["has_patches"]:
                results["issues"].append(
                    "No patch files found in patches/ directory. "
                    "Training will extract patches from WSIs (slower) or use placeholders."
                )
            if not results["has_wsis"] and not results["has_patches"]:
                results["issues"].append(
                    "No WSI files or patches found. Download patches or WSIs for training."
                )
    else:
        results["issues"].append("No .h5ad files found in data directory")
    
    return results


def print_hest_data_summary(data_dir: str) -> None:
    """Print a summary of HEST-1k data in the given directory."""
    results = verify_hest_data(data_dir)
    
    print("=" * 60)
    print("HEST-1k Data Verification")
    print("=" * 60)
    print(f"Directory: {data_dir}")
    print(f"Valid: {'Yes' if results['valid'] else 'No'}")
    print(f"Structure: {results['structure'] or 'Unknown'}")
    print(f"Number of samples: {results['n_samples']}")
    
    if results["structure"] == "hest-1k":
        print(f"Has patch files: {'Yes' if results['has_patches'] else 'No'}")
        print(f"Has WSI files: {'Yes' if results['has_wsis'] else 'No'}")
    
    print(f"Has metadata CSV: {'Yes' if results['has_metadata_csv'] else 'No'}")
    
    if results["sample_ids"]:
        print(f"\nFirst 5 sample IDs: {results['sample_ids'][:5]}")
    
    if results["issues"]:
        print(f"\nIssues:")
        for issue in results["issues"]:
            print(f"  - {issue}")
    
    print("=" * 60)
