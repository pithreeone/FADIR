#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>        # (-A) iService Project ID
#SBATCH --job-name=anyir_train      # (-J) Job name
#SBATCH --partition=8gpus          # (-p) Slurm partition
#SBATCH --nodes=1                  # (-N) Max nodes
#SBATCH --gpus-per-node=1          # 8 GPUs
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=2-00:00:00          # Job duration limit
#SBATCH --output=./logs/train_anyir_1gpu.out
#SBATCH --error=./logs/train_anyir_1gpu.err

module load miniconda3/26.1.1
module load cuda/13.0
module load gcc/11.5
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

# Navigate to the training directory
cd ./universal-image-restoration/config/daclip-sde

torchrun --nproc_per_node=1 --master_port=4444 train_ff.py --opt=options/train_anyir.yml --launcher pytorch
