"""
Preprocessing utilities for histology images and spatial transcriptomics data.
"""

import numpy as np
from typing import Tuple, Optional, List
from PIL import Image

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


def normalize_stain(
    image: np.ndarray,
    method: str = "macenko",
    target_means: Optional[np.ndarray] = None,
    target_stds: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalize H&E stain colors in histology images.
    
    Implements Macenko stain normalization to reduce color variation
    between slides from different sources.
    
    Args:
        image: Input RGB image as numpy array (H, W, 3)
        method: Normalization method ("macenko" or "reinhard")
        target_means: Target channel means for Reinhard method
        target_stds: Target channel stds for Reinhard method
        
    Returns:
        Normalized image as numpy array
    """
    if method == "macenko":
        return _macenko_normalize(image)
    elif method == "reinhard":
        return _reinhard_normalize(image, target_means, target_stds)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def _macenko_normalize(
    image: np.ndarray,
    Io: int = 240,
    alpha: float = 1.0,
    beta: float = 0.15,
) -> np.ndarray:
    """
    Macenko stain normalization.
    
    Reference: Macenko et al., "A method for normalizing histology slides 
    for quantitative analysis", ISBI 2009
    """
    # Reference stain vectors (from original paper)
    HERef = np.array([[0.5626, 0.2159],
                      [0.7201, 0.8012],
                      [0.4062, 0.5581]])
    maxCRef = np.array([1.9705, 1.0308])
    
    h, w, c = image.shape
    image = image.reshape(-1, 3).astype(np.float64)
    
    # Calculate optical density
    OD = -np.log10((image + 1) / Io)
    
    # Remove transparent pixels
    ODhat = OD[~np.any(OD < beta, axis=1)]
    
    if ODhat.shape[0] < 10:
        # Not enough pixels, return original
        return (image.reshape(h, w, c)).astype(np.uint8)
    
    # Compute eigenvectors
    try:
        _, V = np.linalg.eigh(np.cov(ODhat.T))
    except np.linalg.LinAlgError:
        return (image.reshape(h, w, c)).astype(np.uint8)
    
    V = V[:, [2, 1]]
    
    # Project onto plane
    That = np.dot(ODhat, V)
    
    # Find robust extremes
    phi = np.arctan2(That[:, 1], That[:, 0])
    minPhi = np.percentile(phi, alpha)
    maxPhi = np.percentile(phi, 100 - alpha)
    
    v1 = np.dot(V, np.array([np.cos(minPhi), np.sin(minPhi)]))
    v2 = np.dot(V, np.array([np.cos(maxPhi), np.sin(maxPhi)]))
    
    # Ensure H&E order
    if v1[0] > v2[0]:
        HE = np.array([v1, v2]).T
    else:
        HE = np.array([v2, v1]).T
    
    # Normalize columns
    HE = HE / np.linalg.norm(HE, axis=0)
    
    # Concentrations
    Y = OD.T
    try:
        C = np.linalg.lstsq(HE, Y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return (image.reshape(h, w, c)).astype(np.uint8)
    
    maxC = np.percentile(C, 99, axis=1)
    
    # Normalize stain concentrations
    C = C / maxC[:, np.newaxis] * maxCRef[:, np.newaxis]
    
    # Recreate image
    result = Io * np.exp(-np.dot(HERef, C))
    result = np.clip(result, 0, 255).T.reshape(h, w, c)
    
    return result.astype(np.uint8)


def _reinhard_normalize(
    image: np.ndarray,
    target_means: Optional[np.ndarray] = None,
    target_stds: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Reinhard color normalization in LAB color space.
    """
    if not CV2_AVAILABLE:
        raise ImportError("OpenCV is required for Reinhard normalization")
    
    # Default target statistics (typical H&E values)
    if target_means is None:
        target_means = np.array([148.60, 169.30, 105.97])
    if target_stds is None:
        target_stds = np.array([41.56, 9.01, 6.67])
    
    # Convert to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float64)
    
    # Normalize each channel
    for i in range(3):
        lab[:, :, i] = (lab[:, :, i] - lab[:, :, i].mean()) / (lab[:, :, i].std() + 1e-8)
        lab[:, :, i] = lab[:, :, i] * target_stds[i] + target_means[i]
    
    # Clip and convert back
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return result


def extract_patches(
    image: np.ndarray,
    coordinates: np.ndarray,
    patch_size: int = 224,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Extract patches centered on given coordinates.
    
    Args:
        image: Input image as numpy array (H, W, 3)
        coordinates: Array of (x, y) center coordinates, shape (N, 2)
        patch_size: Size of output patches (square)
        scale: Scale factor for coordinates (if coords are at different resolution)
        
    Returns:
        Array of patches, shape (N, patch_size, patch_size, 3)
    """
    h, w = image.shape[:2]
    half_size = patch_size // 2
    patches = []
    
    for x, y in coordinates:
        # Scale coordinates
        x = int(x * scale)
        y = int(y * scale)
        
        # Calculate patch bounds
        x1 = max(0, x - half_size)
        y1 = max(0, y - half_size)
        x2 = min(w, x + half_size)
        y2 = min(h, y + half_size)
        
        # Extract patch
        patch = image[y1:y2, x1:x2]
        
        # Pad if necessary (for edge patches)
        if patch.shape[0] < patch_size or patch.shape[1] < patch_size:
            padded = np.zeros((patch_size, patch_size, 3), dtype=image.dtype)
            ph, pw = patch.shape[:2]
            padded[:ph, :pw] = patch
            patch = padded
        
        patches.append(patch)
    
    return np.array(patches)


def preprocess_expression(
    expression: np.ndarray,
    log_transform: bool = True,
    normalize: bool = True,
    top_genes: Optional[int] = None,
    gene_variance: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess gene expression data.
    
    Args:
        expression: Raw expression matrix (n_spots, n_genes)
        log_transform: Apply log1p transformation
        normalize: Normalize to zero mean, unit variance per gene
        top_genes: Select top N highly variable genes
        gene_variance: Pre-computed gene variance for selection
        
    Returns:
        Tuple of (processed_expression, selected_gene_indices)
    """
    expr = expression.copy().astype(np.float32)
    
    # Log transform
    if log_transform:
        expr = np.log1p(expr)
    
    # Select highly variable genes
    if top_genes is not None:
        if gene_variance is None:
            gene_variance = np.var(expr, axis=0)
        
        top_indices = np.argsort(gene_variance)[-top_genes:]
        expr = expr[:, top_indices]
    else:
        top_indices = np.arange(expr.shape[1])
    
    # Normalize per gene
    if normalize:
        mean = np.mean(expr, axis=0, keepdims=True)
        std = np.std(expr, axis=0, keepdims=True) + 1e-8
        expr = (expr - mean) / std
    
    return expr, top_indices


def compute_highly_variable_genes(
    expression: np.ndarray,
    n_top: int = 1000,
    min_mean: float = 0.0125,
    max_mean: float = 3.0,
    min_disp: float = 0.5,
) -> np.ndarray:
    """
    Compute highly variable genes using scanpy-style method.
    
    Args:
        expression: Log-normalized expression matrix (n_spots, n_genes)
        n_top: Number of top genes to select
        min_mean: Minimum mean expression
        max_mean: Maximum mean expression
        min_disp: Minimum dispersion
        
    Returns:
        Indices of highly variable genes
    """
    mean = np.mean(expression, axis=0)
    var = np.var(expression, axis=0)
    
    # Compute dispersion
    dispersion = var / (mean + 1e-8)
    
    # Filter by mean expression
    mask = (mean > min_mean) & (mean < max_mean)
    
    # Compute normalized dispersion
    mean_filtered = mean[mask]
    dispersion_filtered = dispersion[mask]
    
    # Bin by mean expression
    n_bins = 20
    bins = np.linspace(np.min(mean_filtered), np.max(mean_filtered), n_bins + 1)
    bin_indices = np.digitize(mean_filtered, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    # Normalize dispersion within bins
    norm_dispersion = np.zeros_like(dispersion_filtered)
    for i in range(n_bins):
        bin_mask = bin_indices == i
        if np.sum(bin_mask) > 0:
            bin_disp = dispersion_filtered[bin_mask]
            norm_dispersion[bin_mask] = (bin_disp - np.mean(bin_disp)) / (np.std(bin_disp) + 1e-8)
    
    # Filter by dispersion
    disp_mask = norm_dispersion > min_disp
    
    # Get original indices
    original_indices = np.where(mask)[0][disp_mask]
    
    # Sort by normalized dispersion and select top
    sorted_indices = original_indices[np.argsort(norm_dispersion[disp_mask])[::-1]]
    
    return sorted_indices[:n_top]


def create_tissue_mask(
    image: np.ndarray,
    saturation_threshold: float = 0.05,
    min_area: int = 1000,
) -> np.ndarray:
    """
    Create a tissue mask to exclude background regions.
    
    Args:
        image: RGB image array
        saturation_threshold: Minimum saturation to be considered tissue
        min_area: Minimum contiguous area (in pixels) to keep
        
    Returns:
        Binary mask where True indicates tissue
    """
    if not CV2_AVAILABLE:
        # Simple fallback without OpenCV
        gray = np.mean(image, axis=2)
        return gray < 240  # Simple intensity threshold
    
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1] / 255.0
    
    # Create initial mask
    mask = saturation > saturation_threshold
    
    # Clean up with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = mask.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Remove small regions
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    
    return mask.astype(bool)
