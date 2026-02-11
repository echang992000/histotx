"""
Data augmentation for histology images.

Implements histology-specific augmentations that preserve biological meaning
while improving model generalization.
"""

import numpy as np
import torch
from typing import Tuple, Optional, Dict, Any
from PIL import Image

try:
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class HistologyAugmentation:
    """
    Augmentation pipeline for H&E histology images.
    
    Includes:
    - Geometric: rotation, flipping, scaling
    - Color: brightness, contrast, saturation, hue jittering
    - Histology-specific: stain augmentation
    
    Args:
        p_flip: Probability of horizontal/vertical flip
        p_rotate: Probability of 90-degree rotations
        color_jitter: Strength of color jittering (0-1)
        stain_augment: Whether to apply stain augmentation
        normalize: Whether to apply ImageNet normalization
    """
    
    def __init__(
        self,
        p_flip: float = 0.5,
        p_rotate: float = 0.5,
        color_jitter: float = 0.3,
        stain_augment: bool = True,
        normalize: bool = True,
    ):
        if not TORCHVISION_AVAILABLE:
            raise ImportError("torchvision is required for augmentation")
        
        self.p_flip = p_flip
        self.p_rotate = p_rotate
        self.color_jitter = color_jitter
        self.stain_augment = stain_augment
        self.normalize = normalize
        
        # ImageNet normalization
        self.imagenet_mean = torch.tensor([0.485, 0.456, 0.406])
        self.imagenet_std = torch.tensor([0.229, 0.224, 0.225])
        
        # Color jitter transform
        self.color_transform = T.ColorJitter(
            brightness=color_jitter,
            contrast=color_jitter,
            saturation=color_jitter,
            hue=color_jitter * 0.1,  # Smaller hue variation
        )
    
    def __call__(
        self,
        image: torch.Tensor,
        coordinates: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply augmentations to image and update coordinates if needed.
        
        Args:
            image: Image tensor of shape (3, H, W) or (B, 3, H, W)
            coordinates: Optional coordinates to transform with geometric augs
            
        Returns:
            Tuple of (augmented_image, transformed_coordinates)
        """
        # Handle batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = image.shape[0]
        h, w = image.shape[2:]
        
        augmented = []
        transformed_coords = []
        
        for i in range(batch_size):
            img = image[i]
            coord = coordinates[i] if coordinates is not None else None
            
            # Ensure coord is 2D (handle single coordinate case)
            if coord is not None and coord.dim() == 1:
                coord = coord.unsqueeze(0)  # (2,) -> (1, 2)
                single_coord = True
            else:
                single_coord = False
            
            # Horizontal flip
            if torch.rand(1).item() < self.p_flip:
                img = TF.hflip(img)
                if coord is not None:
                    coord = coord.clone()
                    coord[:, 0] = w - coord[:, 0]
            
            # Vertical flip
            if torch.rand(1).item() < self.p_flip:
                img = TF.vflip(img)
                if coord is not None:
                    coord = coord.clone()
                    coord[:, 1] = h - coord[:, 1]
            
            # 90-degree rotations
            if torch.rand(1).item() < self.p_rotate:
                k = torch.randint(1, 4, (1,)).item()  # 1, 2, or 3
                img = torch.rot90(img, k, [1, 2])
                if coord is not None:
                    coord = self._rotate_coordinates(coord, k, h, w)
            
            # Color jittering
            if self.color_jitter > 0:
                img = self.color_transform(img)
            
            # Stain augmentation
            if self.stain_augment:
                img = self._stain_augment(img)
            
            augmented.append(img)
            if coord is not None:
                # Restore original shape if it was a single coordinate
                if single_coord:
                    coord = coord.squeeze(0)
                transformed_coords.append(coord)
        
        result = torch.stack(augmented)
        
        # Normalize
        if self.normalize:
            result = self._normalize(result)
        
        if squeeze_output:
            result = result.squeeze(0)
        
        if coordinates is not None:
            coords_out = torch.stack(transformed_coords) if transformed_coords else None
            return result, coords_out
        
        return result, None
    
    def _rotate_coordinates(
        self,
        coords: torch.Tensor,
        k: int,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Rotate coordinates by k*90 degrees."""
        coords = coords.clone().float()
        
        for _ in range(k):
            x, y = coords[:, 0].clone(), coords[:, 1].clone()
            coords[:, 0] = h - y
            coords[:, 1] = x
            h, w = w, h  # Swap dimensions
        
        return coords
    
    def _stain_augment(self, image: torch.Tensor) -> torch.Tensor:
        """
        Apply random stain augmentation.
        
        Simulates variation in H&E staining by adjusting
        hematoxylin and eosin channel intensities.
        """
        # Random scaling factors for stain channels
        # Small variations to maintain biological relevance
        h_scale = 0.9 + 0.2 * torch.rand(1).item()
        e_scale = 0.9 + 0.2 * torch.rand(1).item()
        
        # Approximate stain separation in RGB space
        # H (hematoxylin) is roughly blue-purple, E (eosin) is pink
        r, g, b = image[0], image[1], image[2]
        
        # Simple approximation: adjust blue for H, red for E
        b_aug = torch.clamp(b * h_scale, 0, 1)
        r_aug = torch.clamp(r * e_scale, 0, 1)
        
        return torch.stack([r_aug, g, b_aug])
    
    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalization."""
        mean = self.imagenet_mean.view(1, 3, 1, 1).to(image.device)
        std = self.imagenet_std.view(1, 3, 1, 1).to(image.device)
        return (image - mean) / std


class ValidationTransform:
    """
    Transform for validation/inference (no augmentation).
    
    Only applies normalization and tensor conversion.
    """
    
    def __init__(self, normalize: bool = True):
        self.normalize = normalize
        self.imagenet_mean = torch.tensor([0.485, 0.456, 0.406])
        self.imagenet_std = torch.tensor([0.229, 0.224, 0.225])
    
    def __call__(
        self, 
        image: torch.Tensor,
        coordinates: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply validation transforms."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        if self.normalize:
            mean = self.imagenet_mean.view(1, 3, 1, 1).to(image.device)
            std = self.imagenet_std.view(1, 3, 1, 1).to(image.device)
            image = (image - mean) / std
        
        result = image.squeeze(0) if image.shape[0] == 1 else image
        return result, coordinates


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """
    Convert numpy image to torch tensor.
    
    Args:
        image: Numpy array of shape (H, W, 3) with values in [0, 255]
        
    Returns:
        Tensor of shape (3, H, W) with values in [0, 1]
    """
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def tensor_to_numpy(image: torch.Tensor) -> np.ndarray:
    """
    Convert torch tensor to numpy image.
    
    Args:
        image: Tensor of shape (3, H, W) with values in [0, 1]
        
    Returns:
        Numpy array of shape (H, W, 3) with values in [0, 255]
    """
    if image.dim() == 4:
        image = image.squeeze(0)
    
    image = image.cpu().numpy()
    image = np.transpose(image, (1, 2, 0))
    image = (image * 255).clip(0, 255).astype(np.uint8)
    return image
