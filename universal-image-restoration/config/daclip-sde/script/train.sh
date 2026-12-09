#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>        # (-A) iService Project ID
#SBATCH --job-name=extract_array    # (-J) Job name
#SBATCH --partition=16gpus          # (-p) Slurm partition
#SBATCH --nodes=1                  # (-N) Max nodes
#SBATCH --gpus-per-node=8          # 4 GPUs per sub-job
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=8
#SBATCH --time=2-00:00:00          # Array jobs can be shorter
#SBATCH --output=./logs/train_ff_8gpu.out
#SBATCH --error=./logs/train_ff_8gpu.err

module load miniconda3/26.1.1
module load cuda/13.0
module load gcc/11.5
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

# Navigate to the training directory where train_ff.py and options/ are located
cd ./universal-image-restoration/config/daclip-sde

torchrun --nproc_per_node=8 --master_port=4444 train_ff.py --opt=options/train_ff.yml --launcher pytorch
# python train_ff.py --opt=options/train_ff.yml
