#!/bin/bash
# HistoTx Setup and Run Script
# Run this script to create an environment, install dependencies, and run the tutorial

set -e

echo "=========================================="
echo "HistoTx Setup Script"
echo "=========================================="

cd "$(dirname "$0")"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install torch torchvision
pip install numpy matplotlib tqdm pillow scikit-image
pip install jupyter nbconvert ipykernel
pip install timm  # For ViT backbone option

# Install histotx package in development mode
echo "Installing histotx package..."
pip install -e .

# Register kernel for Jupyter
echo "Registering Jupyter kernel..."
python -m ipykernel install --user --name=histotx --display-name="Python (histotx)"

echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To run the tutorial notebook:"
echo "  1. Activate the environment: source venv/bin/activate"
echo "  2. Start Jupyter: jupyter notebook notebooks/tutorial.ipynb"
echo ""
echo "Or run the quick test script:"
echo "  python run_demo.py"
echo ""
