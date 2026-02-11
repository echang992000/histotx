#!/usr/bin/env python3
"""
HistoTx Demo Script

This script demonstrates the core functionality of HistoTx:
1. Creating a model
2. Running on synthetic data
3. Training for a few epochs
4. Running inference

Run this after installing dependencies with: ./setup_and_run.sh
"""

import sys
import os

# Add package to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    print("=" * 60)
    print("HistoTx Demo")
    print("=" * 60)
    
    # Check imports
    print("\n1. Checking dependencies...")
    try:
        import torch
        import numpy as np
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"   ERROR: Missing dependency - {e}")
        print("   Please run: ./setup_and_run.sh")
        return
    
    # Check device
    print("\n2. Checking compute device...")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"   Using Apple MPS (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"   Using CUDA: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        print(f"   Using CPU")
    
    # Import HistoTx
    print("\n3. Importing HistoTx...")
    try:
        from histotx import HistoTxModel
        from histotx.data.dataset import SyntheticHESTDataset, create_dataloader
        from histotx.training.trainer import Trainer, TrainingConfig
        from histotx.training.losses import ExpressionLoss
        print("   HistoTx imported successfully!")
    except ImportError as e:
        print(f"   ERROR: {e}")
        print("   Please install histotx: pip install -e .")
        return
    
    # Create model
    print("\n4. Creating HistoTx model...")
    model = HistoTxModel(
        n_genes=100,           # Reduced for demo
        backbone="resnet50",
        embed_dim=256,         # Reduced for demo
        n_layers=4,            # Reduced for demo
        n_heads=4,
        dropout=0.1,
        pretrained_backbone=True,
        predict_cells=False,
    )
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"   Model created with {param_count:,} parameters")
    
    # Create synthetic dataset
    print("\n5. Creating synthetic dataset...")
    train_dataset = SyntheticHESTDataset(
        n_samples=10,
        n_spots_per_sample=20,  # Reduced for demo
        n_genes=100,
        patch_size=224,
    )
    val_dataset = SyntheticHESTDataset(
        n_samples=3,
        n_spots_per_sample=20,
        n_genes=100,
        patch_size=224,
    )
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Test forward pass
    print("\n6. Testing forward pass...")
    model = model.to(device)
    sample = train_dataset[0]
    
    patches = sample['patches'].unsqueeze(0).to(device)
    coords = sample['coordinates'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(patches, coords)
    
    print(f"   Input patches shape: {patches.shape}")
    print(f"   Output expression shape: {outputs['expression'].shape}")
    
    # Training demo
    print("\n7. Training for 2 epochs (demo)...")
    train_loader = create_dataloader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
    val_loader = create_dataloader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    config = TrainingConfig(
        learning_rate=1e-4,
        epochs=2,
        warmup_epochs=0,
        save_dir="./demo_checkpoints",
        save_every=10,
        early_stopping=False,
        log_every=2,
        use_amp=False,
    )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )
    
    history = trainer.train(epochs=2)
    
    print(f"\n   Training complete!")
    print(f"   Final train loss: {history['train_loss'][-1]:.4f}")
    if history['val_loss']:
        print(f"   Final val loss: {history['val_loss'][-1]:.4f}")
    
    # Inference demo
    print("\n8. Running inference demo...")
    model.eval()
    
    with torch.no_grad():
        test_sample = val_dataset[0]
        test_patches = test_sample['patches'].unsqueeze(0).to(device)
        test_coords = test_sample['coordinates'].unsqueeze(0).to(device)
        
        predictions = model(test_patches, test_coords)
        expr = predictions['expression'].cpu().numpy()
    
    print(f"   Predicted expression shape: {expr.shape}")
    print(f"   Expression mean: {expr.mean():.4f}")
    print(f"   Expression std: {expr.std():.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    print("""
Next steps:
1. Download HEST-1k data from HuggingFace:
   https://huggingface.co/datasets/MahmoodLab/hest

2. Train on real data:
   from histotx import HESTDataset, Trainer
   dataset = HESTDataset("path/to/hest_data")
   trainer = Trainer(model, train_loader)
   trainer.train(epochs=100)

3. Run the full tutorial notebook:
   jupyter notebook notebooks/tutorial.ipynb
""")


if __name__ == "__main__":
    main()
