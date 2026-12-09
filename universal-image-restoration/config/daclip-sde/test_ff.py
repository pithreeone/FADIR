import argparse
import logging
import os.path
import sys
import time
from collections import OrderedDict
import torchvision.utils as tvutils
import yaml
import numpy as np
import torch
import lpips
import math
import torch.nn.functional as F

import options as option
from models import create_model
from models.classifier_model import DegradationClassifierResnet, DegradationClassifier

sys.path.insert(0, "../../")
import utils as util
from data import create_dataloader, create_dataset
from data.util import bgr2ycbcr

from collections import defaultdict
from visualization.plot_feat import plot_features

def run_val_inference_dynamic_tiles(
    model,
    LQ,
    GT,
    deg_type,
    max_num_of_pixels: int,
    tile_size: int,
    need_GT: bool,
):
    """
    Dynamically split large images into fixed-size tiles (with padding)
    to avoid OOM while matching training distribution.

    LQ, GT: (B, C, H, W)
    """
    if GT is not None:
        assert LQ.dim() == 4 and GT.dim() == 4, \
            f"Expected 4D tensors, got {LQ.shape}, {GT.shape}"

    B, C, H, W = LQ.shape

    # ---- small image: no tiling ----
    if H*W <= max_num_of_pixels:
        model.feed_data(LQ, GT, deg_type=deg_type)
        with torch.no_grad():
            _, output_feat = model.test()
        visuals = model.get_current_visuals(need_GT)
        if not need_GT:
            GT = LQ
        return (
            output_feat,
            util.tensor2img(visuals["Output"].squeeze()),
            util.tensor2img(LQ.squeeze()),
            util.tensor2img(GT.squeeze()),
        )

    # ---- pad to multiples of tile_size ----
    pad_h = (math.ceil(H / tile_size) * tile_size) - H
    pad_w = (math.ceil(W / tile_size) * tile_size) - W

    # reflect padding is preferred for restoration
    LQ_pad = F.pad(LQ, (0, pad_w, 0, pad_h), mode="reflect")
    GT_pad = F.pad(GT, (0, pad_w, 0, pad_h), mode="reflect")

    _, _, H_pad, W_pad = LQ_pad.shape
    n_h = H_pad // tile_size
    n_w = W_pad // tile_size

    out_full = None

    # ---- fixed-size tiling ----
    for i in range(n_h):
        h_start = i * tile_size
        h_end = h_start + tile_size

        for j in range(n_w):
            w_start = j * tile_size
            w_end = w_start + tile_size

            hs = slice(h_start, h_end)
            ws = slice(w_start, w_end)

            LQ_t = LQ_pad[:, :, hs, ws]
            GT_t = GT_pad[:, :, hs, ws]

            model.feed_data(LQ_t, GT_t, deg_type=deg_type)
            with torch.no_grad():
                _, output_feat = model.test()

            visuals = model.get_current_visuals()
            out_t = visuals["Output"]

            if out_t.dim() == 4:
                out_t = out_t.squeeze(0)
            assert out_t.dim() == 3, out_t.shape

            if out_full is None:
                out_full = torch.zeros(
                    (out_t.shape[0], H_pad, W_pad),
                    device=out_t.device,
                    dtype=out_t.dtype,
                )

            out_full[:, hs, ws] = out_t

            # ---- free memory aggressively ----
            del LQ_t, GT_t, out_t, visuals
            torch.cuda.empty_cache()

    # ---- crop padding ----
    out_full = out_full[:, :H, :W]

    return (
        output_feat,
        util.tensor2img(out_full),
        util.tensor2img(LQ.squeeze()),
        util.tensor2img(GT.squeeze()),
    )

#### options
parser = argparse.ArgumentParser()
parser.add_argument("--opt", type=str, required=True, help="Path to options YMAL file.")
parser.add_argument("--dataset_path", type=str, default='options/test_dataset.yml', help="Path to dataset YMAL file.")
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)
opt = option.dict_to_nonedict(opt)

with open(args.dataset_path, 'r') as f:
    dataset_path = yaml.safe_load(f)
    print(dataset_path)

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
for dataset_name in opt["datasets"]:
    dataset_opt = dataset_path[dataset_name]
    dataset_opt['name'] = dataset_opt.get('name', dataset_name)
    dataset_opt['phase'] = 'test'
    dataset_opt["scale"] = 1
    dataset_opt['color'] = None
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

# print("debug")
device = model.device
deg_list = opt['distortion']
if opt['dc_model'] == 'DegradationClassifierResnet':
    dc_model = DegradationClassifierResnet(len(deg_list))
elif opt['dc_model'] == 'DegradationClassifier':
    dc_model = DegradationClassifier(len(deg_list))
else:
    dc_model = None
if dc_model is not None:
    dc_model = dc_model.to(device)
    dc_model.load_state_dict(torch.load(opt['path']['pretrain_model_DC']))
    dc_model = dc_model.eval()

lpips_fn = lpips.LPIPS(net='alex').to(device)

deg_embedding = model.model.module.deg_embedding.weight.cpu()
deg_embedding = torch.nn.functional.normalize(deg_embedding, dim=1)
print("deg_embedding", deg_embedding.shape)
print("Cosine similarity:", deg_embedding @ deg_embedding.T)

all_deg_feats = {}

for test_loader in test_loaders:
    test_set_name = test_loader.dataset.opt["name"]  # path opt['']
    logger.info("\nTesting [{:s}]...".format(test_set_name))
    test_start_time = time.time()
    dataset_dir = os.path.join(opt["path"]["results_root"], test_set_name)

    util.mkdir(dataset_dir)

    test_results = OrderedDict()
    test_results["psnr"] = []
    test_results["ssim"] = []
    test_results["psnr_y"] = []
    test_results["ssim_y"] = []
    test_results["lpips"] = []
    test_times = []
    deg_feats = []
    stage_features = defaultdict(list)
    for i, test_data in enumerate(test_loader):
        torch.cuda.empty_cache()
        # if i >= 100:
        #     break
        
        single_img_psnr = []
        single_img_ssim = []
        single_img_psnr_y = []
        single_img_ssim_y = []
        need_GT = False if test_loader.dataset.opt.get("dataroot_GT", None) is None else True
        img_path = test_data["GT_path"][0] if need_GT else test_data["LQ_path"][0]
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        #### input dataset_LQ
        LQ, GT = test_data["LQ"], test_data.get("GT", None)

        h, w = LQ.shape[2], LQ.shape[3]
        new_h = h - (h % 16)
        new_w = w - (w % 16)
        # LQ = LQ[:, :, :new_h, :new_w]
        # GT = GT[:, :, :new_h, :new_w]

        if dc_model is not None:
            with torch.no_grad():
                logits = dc_model(LQ.to(device))
            pred_deg = torch.argmax(logits, dim=1).cpu().item()
            deg_type = [deg_list[pred_deg]]
        else:
            deg_type = [test_set_name]
            # deg_type = ['low']

        if opt["use_tiling"]:
            max_num_of_pixels = opt["tiling"]["max_num_of_pixels"]
            tile_size = opt["tiling"]["tile_size"]
        else:
            max_num_of_pixels = 1e10
            tile_size = None

        tic = time.time()
        output_feat, output, lq_img, gt_img = run_val_inference_dynamic_tiles(
            model=model,
            LQ=LQ,
            GT=GT,
            deg_type=deg_type,
            max_num_of_pixels=max_num_of_pixels,
            tile_size=tile_size,
            need_GT=need_GT,
        )
        toc = time.time()
        test_times.append(toc - tic)

        # for stage_name, stage_feat in output_feat.items():
        #     stage_features[stage_name].append(stage_feat.cpu())

        SR_img = output
        LQ_ = lq_img
        GT_ = gt_img

        suffix = opt["suffix"]
        if suffix:
            save_img_path = os.path.join(dataset_dir, img_name + suffix + ".png")
        else:
            save_img_path = os.path.join(dataset_dir, img_name + ".png")
        util.save_img(output, save_img_path)

        # remove it if you only want to save output images
        LQ_img_path = os.path.join(dataset_dir, img_name + "_LQ.png")
        GT_img_path = os.path.join(dataset_dir, img_name + "_HQ.png")
        util.save_img(lq_img, LQ_img_path)
        util.save_img(gt_img, GT_img_path)

        if need_GT:
            gt_img = gt_img / 255.0
            sr_img = output / 255.0

            psnr = util.calculate_psnr(sr_img * 255, gt_img * 255)
            ssim = util.calculate_ssim(sr_img * 255, gt_img * 255)

            gt_img_ = gt_img.transpose(2, 0, 1)
            sr_img_ = sr_img.transpose(2, 0, 1)
            lp_score = lpips_fn(
                torch.tensor(gt_img_).to(device).float() * 2 - 1, torch.tensor(sr_img_).to(device).float() * 2 - 1
            ).squeeze().item()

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

    all_deg_feats[test_set_name] = stage_features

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

    print(f"average test time: {np.mean(test_times):.4f}")

# stage_name_list = ['enc_0', 'enc_1', 'enc_2', 'enc_3', 'mid', 'dec_0', 'dec_1', 'dec_2', 'dec_3']
# for stage_name in stage_name_list:
#     save_path = os.path.join("visualization/each_stage_feat", f"img_{stage_name}.png")
#     plot_features(all_deg_feats, target_stage=stage_name, save_path=save_path)