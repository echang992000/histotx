#!/usr/bin/env python3
"""
Full HistoTx Tutorial Script

This runs all the key steps from the tutorial notebook.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

print("=" * 60)
print("HistoTx Full Tutorial")
print("=" * 60)

# 1. Check device
print("\n1. Checking compute device...")
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"   Using Apple MPS (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"   Using CUDA: {torch.cuda.get_device_name()}")
else:
    device = torch.device("cpu")
    print(f"   Using CPU")

print(f"   PyTorch version: {torch.__version__}")

# 2. Import HistoTx
print("\n2. Importing HistoTx...")
from histotx import HistoTxModel
from histotx.data.dataset import SyntheticHESTDataset, create_dataloader
from histotx.training.trainer import Trainer, TrainingConfig
from histotx.inference.predictor import Predictor
print("   HistoTx imported successfully!")

# 3. Create datasets
print("\n3. Creating synthetic datasets...")
train_dataset = SyntheticHESTDataset(
    n_samples=50,
    n_spots_per_sample=100,
    n_genes=1000,
    patch_size=224,
)
val_dataset = SyntheticHESTDataset(
    n_samples=10,
    n_spots_per_sample=100,
    n_genes=1000,
    patch_size=224,
)
print(f"   Training samples: {len(train_dataset)}")
print(f"   Validation samples: {len(val_dataset)}")

# 4. Examine a sample
print("\n4. Examining a sample...")
sample = train_dataset[0]
print(f"   Patches shape: {sample['patches'].shape}")
print(f"   Expression shape: {sample['expression'].shape}")
print(f"   Coordinates shape: {sample['coordinates'].shape}")

# 5. Create model
print("\n5. Creating HistoTx model...")
model = HistoTxModel(
    n_genes=1000,
    backbone="resnet50",
    embed_dim=512,
    n_layers=8,
    n_heads=8,
    dropout=0.1,
    pretrained_backbone=True,
    predict_cells=True,
)
param_counts = model.count_parameters()
print(f"   Total parameters: {param_counts['total']:,}")
for name, count in param_counts.items():
    if name != 'total':
        print(f"     - {name}: {count:,}")

# 6. Test forward pass
print("\n6. Testing forward pass...")
model = model.to(device)
batch_patches = sample['patches'].unsqueeze(0).to(device)
batch_coords = sample['coordinates'].unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(batch_patches, batch_coords)

print("   Model outputs:")
for key, value in outputs.items():
    print(f"     - {key}: {value.shape}")

# 7. Create data loaders
print("\n7. Creating data loaders...")
train_loader = create_dataloader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
val_loader = create_dataloader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
print(f"   Train loader: {len(train_loader)} batches")
print(f"   Val loader: {len(val_loader)} batches")

# 8. Configure training
print("\n8. Configuring training...")
config = TrainingConfig(
    learning_rate=1e-4,
    weight_decay=0.05,
    epochs=5,  # Short training for demo
    warmup_epochs=1,
    scheduler="cosine",
    use_amp=False,
    gradient_clip=1.0,
    save_dir="./tutorial_checkpoints",
    save_every=5,
    early_stopping=False,
    log_every=10,
)
print(f"   Learning rate: {config.learning_rate}")
print(f"   Epochs: {config.epochs}")
print(f"   Save directory: {config.save_dir}")

# 9. Create trainer
print("\n9. Creating trainer...")
# Create fresh model for training
train_model = HistoTxModel(
    n_genes=1000,
    backbone="resnet50",
    embed_dim=512,
    n_layers=8,
    n_heads=8,
    dropout=0.1,
    predict_cells=False,  # Expression only for faster training
)

trainer = Trainer(
    model=train_model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
)
print(f"   Trainer created on {trainer.device}")

# 10. Train
print("\n10. Training model (5 epochs)...")
history = trainer.train(epochs=5)

print(f"\n   Training complete!")
print(f"   Final train loss: {history['train_loss'][-1]:.4f}")
if history['val_loss']:
    print(f"   Final val loss: {history['val_loss'][-1]:.4f}")

# 11. Plot training history
print("\n11. Plotting training history...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history['train_loss'], label='Train')
if history['val_loss']:
    axes[0].plot(history['val_loss'], label='Validation')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss')
axes[0].legend()

axes[1].plot(history['learning_rate'])
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Learning Rate')
axes[1].set_title('Learning Rate Schedule')

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
print("   Saved training_history.png")

# 12. Run inference
print("\n12. Running inference...")
predictor = Predictor(
    model=trainer.model,
    device="auto",
    batch_size=16,
    stain_normalize=False,  # Skip for synthetic data
)

# Create synthetic test image
test_image = np.random.randint(150, 255, (1000, 1000, 3), dtype=np.uint8)
test_image[:, :, 0] = np.clip(test_image[:, :, 0] + 20, 0, 255)
test_image[:, :, 2] = np.clip(test_image[:, :, 2] + 30, 0, 255)

result = predictor.predict(
    test_image,
    patch_size=224,
    stride=112,
    tissue_mask=False,
)

print(f"   Prediction results:")
print(f"     Expression shape: {result.expression.shape}")
print(f"     Coordinates shape: {result.coordinates.shape}")
print(f"     Number of spots: {len(result.coordinates)}")

# 13. Visualize predictions
print("\n13. Visualizing predictions...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, ax in enumerate(axes.flat):
    scatter = ax.scatter(
        result.coordinates[:, 0],
        result.coordinates[:, 1],
        c=result.expression[:, idx],
        cmap='viridis',
        s=30,
    )
    plt.colorbar(scatter, ax=ax)
    ax.set_title(f'Gene {idx}')
    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Y coordinate')
    ax.invert_yaxis()

plt.suptitle('Predicted Gene Expression', fontsize=14)
plt.tight_layout()
plt.savefig('prediction_visualization.png', dpi=150)
print("   Saved prediction_visualization.png")

# 14. Expression heatmap
print("\n14. Creating expression heatmap...")
plt.figure(figsize=(12, 6))
plt.imshow(result.expression[:50, :50].T, aspect='auto', cmap='RdBu_r')
plt.colorbar(label='Expression (normalized)')
plt.xlabel('Spot')
plt.ylabel('Gene')
plt.title('Expression Heatmap (first 50 spots × 50 genes)')
plt.tight_layout()
plt.savefig('expression_heatmap.png', dpi=150)
print("   Saved expression_heatmap.png")

# 15. Save model
print("\n15. Saving model...")
model_path = "./tutorial_checkpoints/histotx_final.pt"
trainer.model.save(model_path)
print(f"   Model saved to: {model_path}")

# Summary
print("\n" + "=" * 60)
print("Tutorial Complete!")
print("=" * 60)
print(f"""
Generated files:
  - training_history.png: Training loss and learning rate plots
  - prediction_visualization.png: Gene expression predictions
  - expression_heatmap.png: Expression matrix heatmap
  - tutorial_checkpoints/: Model checkpoints

Model statistics:
  - Parameters: {param_counts['total']:,}
  - Final train loss: {history['train_loss'][-1]:.4f}
  - Final val loss: {history['val_loss'][-1]:.4f}
  - Spots predicted: {len(result.coordinates)}
  - Genes predicted: {result.expression.shape[1]}
""")
