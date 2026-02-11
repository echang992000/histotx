"""
HistoTx: Transformer-based spatial transcriptomics prediction from histology images.

This package provides tools to predict gene expression and cell locations
from H&E-stained histology images using a transformer-based architecture.
"""

__version__ = "0.1.0"

from histotx.models.histotx_model import HistoTxModel
from histotx.data.dataset import (
    HESTDataset,
    SyntheticHESTDataset,
    create_dataloader,
    verify_hest_data,
    print_hest_data_summary,
)
from histotx.training.trainer import Trainer
from histotx.inference.predictor import Predictor

__all__ = [
    "HistoTxModel",
    "HESTDataset",
    "SyntheticHESTDataset",
    "create_dataloader",
    "verify_hest_data",
    "print_hest_data_summary",
    "Trainer",
    "Predictor",
    "__version__",
]
