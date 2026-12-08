#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="${PART2_CUDA_HOME:-/hpc2ssd/softwares/cuda/cuda-11.8}"
export PATH="$CUDA_HOME/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH=""
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PROJECT/.cache/huggingface"
export TORCH_HOME="$PROJECT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/part2/torch_extensions"
export TORCH_CUDA_ARCH_LIST=8.6
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
cd "$PROJECT"
exec "$PROJECT/envs/part2/bin/python" "$@"
