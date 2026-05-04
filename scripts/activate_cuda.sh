#!/bin/bash
# Activate venv and set up CUDA paths for onnxruntime-gpu
# Usage: source scripts/activate_cuda.sh

# Get the script's directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Activate venv
if [[ -f "$PROJECT_ROOT/.venv/Scripts/activate" ]]; then
    # Windows (Git Bash / MSYS)
    source "$PROJECT_ROOT/.venv/Scripts/activate"
elif [[ -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    # Linux / macOS
    source "$PROJECT_ROOT/.venv/bin/activate"
else
    echo "Error: Could not find venv at $PROJECT_ROOT/.venv"
    return 1
fi

# Add CUDA DLL paths (Windows-specific, harmless on Linux)
CUDNN_BIN="$VIRTUAL_ENV/lib/site-packages/nvidia/cudnn/bin"
CUBLAS_BIN="$VIRTUAL_ENV/lib/site-packages/nvidia/cublas/bin"

if [[ -d "$CUDNN_BIN" ]]; then
    export PATH="$CUDNN_BIN:$CUBLAS_BIN:$PATH"
    echo "✅ CUDA paths added to PATH"
else
    echo "⚠️  CUDA packages not found - run: pip install nvidia-cudnn-cu12 nvidia-cublas-cu12"
fi

echo "✅ Environment ready: $(python --version)"
