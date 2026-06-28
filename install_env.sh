#!/bin/bash

echo "Creating SRNFWI environment..."

# Initialize conda
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh

# Create environment
conda env create -f environment.yml

# Activate the environment (make sure the name is correct)
conda activate SRNFWI

echo "Activated environment:"
which python

# Test PyTorch
echo "Checking torch..."
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

echo "Done!"
