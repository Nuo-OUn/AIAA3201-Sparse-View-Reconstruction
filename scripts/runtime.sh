#!/usr/bin/env bash
# Source this in every compute job to avoid mixing the user's old CUDA libraries.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME=/hpc2ssd/softwares/cuda/cuda-12.4
export PATH="$CUDA_HOME/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH=""
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PROJECT/.cache/huggingface"
export TORCH_HOME="$PROJECT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PYTHON="$PROJECT/envs/part1/bin/python"
cd "$PROJECT"
