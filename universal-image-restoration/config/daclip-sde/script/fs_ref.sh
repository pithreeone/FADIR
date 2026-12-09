#!/bin/bash
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --job-name=fs_ref
#SBATCH --partition=gp1d
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --time=0-00:15:00
#SBATCH --output=./logs/fs_ref.out
#SBATCH --error=./logs/fs_ref.err

module load miniconda3
module load cuda/12.8
conda activate daclip
export PATH="$CONDA_PREFIX/bin:$PATH"

cd ./universal-image-restoration/config/daclip-sde

# dc_weight=1.0 -> output == FS, so logged PSNR/SSIM/LPIPS are the FS regression baseline.
python test_fs.py --opt options/fs_ref.yml
