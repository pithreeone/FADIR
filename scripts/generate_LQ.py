"""Synthesize noisy low-quality images by adding Gaussian noise.

Example (CBSD68, sigma=25):
    python scripts/generate_LQ.py --input datasets/test/denoising_testsets/CBSD68 \
        --output datasets/test/denoising_testsets/CBSD68_25 --sigma 25
"""
import argparse
import os
import sys

import cv2
import numpy as np

# import data/ from the repository root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.noise import add_gaussian_noise

IMG_EXTENSIONS = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', 'tif']


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def generate_LQ(input_dir, output_dir, sigma):
    os.makedirs(output_dir, exist_ok=True)
    filenames = sorted(f for f in os.listdir(input_dir) if is_image_file(f))
    for i, filename in enumerate(filenames):
        print("No.{} -- Processing {}".format(i, filename))
        image = cv2.imread(os.path.join(input_dir, filename)) / 255.
        image_LQ = (add_gaussian_noise(image, sigma=sigma) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, filename), image_LQ)
    print("Finished: {} images".format(len(filenames)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Folder of clean (GT) images.")
    parser.add_argument("--output", required=True, help="Folder to write the noisy images to.")
    parser.add_argument("--sigma", type=float, required=True, help="Noise level on the [0, 255] scale.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()
    np.random.seed(args.seed)
    generate_LQ(args.input, args.output, args.sigma)
