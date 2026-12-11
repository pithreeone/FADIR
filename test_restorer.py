import argparse
import logging
import math
import os.path
from collections import OrderedDict

import lpips
import torch
import torch.nn.functional as F
import yaml

import options as option
import utils as util
from data import create_dataloader, create_dataset
from models import create_model


def run_inference(model, LQ, deg_type, max_num_of_pixels=None, tile_size=None):
    """
    Restore LQ (1, C, H, W). Images with more than `max_num_of_pixels` pixels are
    reflect-padded to a multiple of `tile_size` and restored tile by tile.
    Returns the output as a (C, H, W) tensor.
    """
    _, _, H, W = LQ.shape

    if max_num_of_pixels is None or H * W <= max_num_of_pixels:
        model.feed_data(LQ, deg_type=deg_type)
        return model.test()[0].float().cpu()

    # ---- pad to multiples of tile_size ----
    pad_h = (math.ceil(H / tile_size) * tile_size) - H
    pad_w = (math.ceil(W / tile_size) * tile_size) - W
    LQ_pad = F.pad(LQ, (0, pad_w, 0, pad_h), mode="reflect")
    _, C, H_pad, W_pad = LQ_pad.shape

    out_full = torch.zeros((C, H_pad, W_pad))
    for h_start in range(0, H_pad, tile_size):
        for w_start in range(0, W_pad, tile_size):
            hs = slice(h_start, h_start + tile_size)
            ws = slice(w_start, w_start + tile_size)
            model.feed_data(LQ_pad[:, :, hs, ws], deg_type=deg_type)
            out_full[:, hs, ws] = model.test()[0].float().cpu()
            torch.cuda.empty_cache()

    return out_full[:, :H, :W]

#### options
parser = argparse.ArgumentParser()
parser.add_argument("--opt", type=str, required=True, help="Path to the options YAML file.")
parser.add_argument("--dataset_path", type=str, default='options/test_dataset.yml', help="Path to the dataset YAML file.")
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)
opt = option.dict_to_nonedict(opt)

with open(args.dataset_path, 'r') as f:
    dataset_path = yaml.safe_load(f)

#### mkdir and logger
util.mkdirs(
    (
        path
        for key, path in opt["path"].items()
        if not key == "experiments_root"
        and "pretrain_model" not in key
        and "resume" not in key
    )
)
util.setup_logger(
    "base",
    opt["path"]["log"],
    "test_" + opt["name"],
    level=logging.INFO,
    screen=True,
    tofile=True,
)
logger = logging.getLogger("base")
logger.info(option.dict2str(opt))

#### Create test dataset and dataloader
test_loaders = []
# the test sets listed in the config that the dataset file defines
for dataset_name in [name for name in opt["datasets"] if name in dataset_path]:
    dataset_opt = dataset_path[dataset_name]
    dataset_opt['name'] = dataset_opt.get('name', dataset_name)
    dataset_opt['phase'] = 'test'
    test_set = create_dataset(dataset_opt)
    test_loader = create_dataloader(test_set, dataset_opt)
    logger.info(
        "Number of test images in [{:s}]: {:d}".format(
            dataset_opt["name"], len(test_set)
        )
    )
    test_loaders.append(test_loader)

# load pretrained model by default
model = create_model(opt)
device = model.device

lpips_fn = lpips.LPIPS(net='alex').to(device)

if opt["use_tiling"]:
    max_num_of_pixels = opt["tiling"]["max_num_of_pixels"]
    tile_size = opt["tiling"]["tile_size"]
else:
    max_num_of_pixels, tile_size = None, None

for test_loader in test_loaders:
    test_set_name = test_loader.dataset.opt["name"]
    logger.info("\nTesting [{:s}]...".format(test_set_name))
    dataset_dir = os.path.join(opt["path"]["results_root"], test_set_name)
    util.mkdir(dataset_dir)

    test_results = OrderedDict()
    test_results["psnr"] = []
    test_results["ssim"] = []
    test_results["lpips"] = []
    for i, test_data in enumerate(test_loader):
        torch.cuda.empty_cache()

        need_GT = test_loader.dataset.opt.get("dataroot_GT", None) is not None
        img_path = test_data["GT_path"][0] if need_GT else test_data["LQ_path"][0]
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        LQ = test_data["LQ"]
        output = run_inference(model, LQ, [test_set_name], max_num_of_pixels, tile_size)  # (C, H, W), RGB
        output_img = util.tensor2img(output)  # uint8, BGR

        suffix = opt["suffix"] or ""
        util.save_img(output_img, os.path.join(dataset_dir, img_name + suffix + ".png"))
        util.save_img(util.tensor2img(LQ), os.path.join(dataset_dir, img_name + "_LQ.png"))

        if need_GT:
            GT = test_data["GT"]
            gt_img = util.tensor2img(GT)
            util.save_img(gt_img, os.path.join(dataset_dir, img_name + "_HQ.png"))

            psnr = util.calculate_psnr(output_img, gt_img)
            ssim = util.calculate_ssim(output_img, gt_img)
            # LPIPS on RGB tensors in [-1, 1], as in test.py
            lp_score = lpips_fn(GT.to(device) * 2 - 1, output[None].to(device) * 2 - 1).squeeze().item()

            test_results["psnr"].append(psnr)
            test_results["ssim"].append(ssim)
            test_results["lpips"].append(lp_score)

            logger.info(
                "img{:3d}:{:15s} - PSNR: {:.6f} dB; SSIM: {:.6f}; LPIPS: {:.6f}".format(
                    i, img_name, psnr, ssim, lp_score
                )
            )
        else:
            logger.info(img_name)

    if len(test_results["psnr"]) != 0:
        ave_lpips = sum(test_results["lpips"]) / len(test_results["lpips"])
        ave_psnr = sum(test_results["psnr"]) / len(test_results["psnr"])
        ave_ssim = sum(test_results["ssim"]) / len(test_results["ssim"])
        logger.info(
            "----Average PSNR/SSIM results for {}----\n\tPSNR: {:.6f} dB; SSIM: {:.6f}\n".format(
                test_set_name, ave_psnr, ave_ssim
            )
        )

        logger.info(
            "----average LPIPS\t: {:.6f}\n".format(ave_lpips)
        )
