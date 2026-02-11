# HistoTx

**Transformer-based spatial transcriptomics prediction from histology images**

HistoTx is a deep learning package that predicts spatial transcriptomic composition (cell locations and gene expression levels) from H&E-stained histology images using a transformer-based architecture.

## Features

- **Gene Expression Prediction**: Predict expression levels for 1000+ genes from histology patches
- **Cell Localization**: Estimate cell density and centroid locations
- **Spatial Awareness**: Transformer architecture captures spatial dependencies between tissue regions
- **MacBook Compatible**: Optimized for training on Apple Silicon with MPS acceleration

## Architecture

```
Histology Image → Patch Extraction → ResNet50 Backbone → Spatial Transformer → Gene/Cell Heads
```

- **Backbone**: ResNet50 for feature extraction (2048-dim → 512-dim)
- **Transformer**: 8-layer encoder with 512 dimensions, 8 attention heads
- **Outputs**: Gene expression matrix + cell location predictions

## Installation

```bash
# Clone the repository
git clone https://github.com/histotx/histotx.git
cd histotx

# Install dependencies
pip install -e .
```

## Quick Start

```python
from histotx import HistoTxModel, HESTDataset, Trainer

# Load model
model = HistoTxModel(
    n_genes=1000,
    backbone="resnet50",
    n_layers=8,
    dim=512,
    n_heads=8
)

# Load dataset
dataset = HESTDataset(
    data_dir="path/to/hest_data",
    split="train"
)

# Train
trainer = Trainer(model, dataset, batch_size=64, lr=1e-4)
trainer.train(epochs=100)

# Inference
from histotx import Predictor
predictor = Predictor(model, checkpoint="path/to/checkpoint.pt")
expression, cells = predictor.predict("path/to/histology.tif")
```

## Dataset

HistoTx is designed to work with the [HEST-1k dataset](https://huggingface.co/datasets/MahmoodLab/hest):

- 1,229 spatial transcriptomic profiles
- 2.1M expression-morphology pairs
- 26 organs, multiple cancer types

## Training

See `notebooks/tutorial.ipynb` for a complete training example.

## Citation

If you use HistoTx in your research, please cite:

```bibtex
@software{histotx2024,
  title={HistoTx: Transformer-based Spatial Transcriptomics from Histology},
  year={2024},
  url={https://github.com/histotx/histotx}
}
```

## License

MIT License
