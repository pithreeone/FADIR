#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>        # (-A) iService Project ID
#SBATCH --job-name=eval_ff         # (-J) Job name
#SBATCH --partition=normal          # (-p) Slurm partition
#SBATCH --nodes=1                  # (-N) Max nodes
#SBATCH --gpus-per-node=1          # 4 GPUs per sub-job
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --time=1-00:00:00          # Array jobs can be shorter
#SBATCH --output=./logs/eval_fs_SS_rho0.1.out
#SBATCH --error=./logs/eval_fs_SS_rho0.1.err

module load miniconda3
module load cuda/12.4
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

# Navigate to the training directory where train_ff.py and options/ are located
cd ./universal-image-restoration/config/daclip-sde

python test_fs.py --opt=options/test_fs.yml