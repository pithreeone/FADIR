#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --job-name=diag_gap
#SBATCH --partition=gp1d
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --time=0-00:30:00
#SBATCH --output=./logs/diag_gap.out
#SBATCH --error=./logs/diag_gap.err

module load miniconda3
module load cuda/12.8
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

cd ./universal-image-restoration/config/daclip-sde

# Diagnostic: is the diffusion-vs-GT PSNR gap a removable global bias/gain, or trajectory error?
python test_fs.py --opt options/diag_gap.yml
