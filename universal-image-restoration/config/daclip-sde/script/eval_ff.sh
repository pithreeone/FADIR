#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>        # (-A) iService Project ID
#SBATCH --job-name=eval_ff         # (-J) Job name
#SBATCH --partition=8gpus          # (-p) Slurm partition
#SBATCH --nodes=1                  # (-N) Max nodes
#SBATCH --gpus-per-node=1          # 4 GPUs per sub-job
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=8
#SBATCH --time=0-01:00:00          # Array jobs can be shorter
#SBATCH --output=./logs/eval_ff.out
#SBATCH --error=./logs/eval_ff.err

module load miniconda3/26.1.1
module load cuda/13.0
module load gcc/11.5
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

# Navigate to the training directory where train_ff.py and options/ are located
cd ./universal-image-restoration/config/daclip-sde

python test_ff.py --opt=options/test_ff.yml