import argparse
import logging
import os.path
from collections import OrderedDict

import lpips
import numpy as np
import torch
import yaml
from tqdm import tqdm

import options as option
import utils as util
from data import create_dataloader, create_dataset
from models import create_model

# images with more pixels than this are restored as four quadrants when `use_tiling` is on
MAX_NUM_OF_PIXELS = 300000

#### options
parser = argparse.ArgumentParser()
parser.add_argument("--opt", type=str, required=True, help="Path to the options YAML file.")
parser.add_argument("--dataset_path", type=str, default='options/test_dataset.yml', help="Path to the dataset YAML file.")
parser.add_argument("--deg_type", type=str, default=None,
                    help="Degradation type to condition on (default: the test set's name).")
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)
opt = option.dict_to_nonedict(opt)
opt_restorer = option.simple_parse(opt['restorer_opt'])
opt_restorer["gpu_ids"] = opt["gpu_ids"]

if opt.get("manual_seed") is not None:
    seed = int(opt["manual_seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
model = create_model(opt, opt_restorer=opt_restorer)
device = model.device

sde = util.IRSDE(**opt["sde"], device=device)
sde.set_model(model.model)
lpips_fn = lpips.LPIPS(net='alex').to(device)

for test_loader in test_loaders:
    test_set_name = test_loader.dataset.opt["name"]
    logger.info("\nTesting [{:s}]...".format(test_set_name))
    dataset_dir = os.path.join(opt["path"]["results_root"], test_set_name)
    util.mkdir(dataset_dir)

    test_results = OrderedDict()
    test_results["psnr"] = []
    test_results["ssim"] = []
    test_results["lpips"] = []
    for i, test_data in enumerate(tqdm(test_loader, desc=test_set_name, dynamic_ncols=True)):
        need_GT = test_loader.dataset.opt.get("dataroot_GT", None) is not None
        img_path = test_data["GT_path"][0] if need_GT else test_data["LQ_path"][0]
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        #### input dataset_LQ
        LQ, GT = test_data["LQ"], test_data.get("GT", None)
        deg_type = [args.deg_type or test_set_name]

        # crop to a multiple of the network stride (32 when tiling, so each quadrant is a multiple of 16)
        h, w = LQ.shape[2], LQ.shape[3]
        use_tiling = opt['use_tiling'] and h * w > MAX_NUM_OF_PIXELS
        stride = 32 if use_tiling else 16
        new_h, new_w = h - (h % stride), w - (w % stride)
        LQ = LQ[:, :, :new_h, :new_w]
        if need_GT:
            GT = GT[:, :, :new_h, :new_w]

        if use_tiling:
            h_half, w_half = new_h // 2, new_w // 2
            quads = [
                (slice(None, h_half), slice(None, w_half)),  # top-left
                (slice(None, h_half), slice(w_half, None)),  # top-right
                (slice(h_half, None), slice(None, w_half)),  # bottom-left
                (slice(h_half, None), slice(w_half, None)),  # bottom-right
            ]
            outputs = []
            reg_preds = []
            for hs, ws in quads:
                LQ_q = LQ[:, :, hs, ws]
                GT_q = GT[:, :, hs, ws] if need_GT else None
                noisy_state = sde.noise_state(LQ_q)
                model.feed_data(noisy_state, LQ_q, GT_q, deg_type=deg_type)
                model.test(sde)
                visuals = model.get_current_visuals(need_GT)
                outputs.append(util.tensor2img(visuals["Output"].squeeze()))  # uint8 (H, W, C), BGR
                reg_preds.append(util.tensor2img(visuals["reg_pred"].squeeze()))

            output_img = np.concatenate([np.concatenate(outputs[:2], axis=1), np.concatenate(outputs[2:], axis=1)], axis=0)
            restorer_ = np.concatenate([np.concatenate(reg_preds[:2], axis=1), np.concatenate(reg_preds[2:], axis=1)], axis=0)
            output = torch.tensor(output_img, dtype=torch.float32).permute(2, 0, 1)[[2, 1, 0], :, :] / 255  # RGB
            LQ_ = util.tensor2img(LQ.squeeze())
            if need_GT:
                GT_ = util.tensor2img(GT.squeeze())
        else:
            noisy_state = sde.noise_state(LQ)
            model.feed_data(noisy_state, LQ, GT, deg_type=deg_type)
            model.test(sde)
            visuals = model.get_current_visuals(need_GT)
            output = visuals["Output"].squeeze()
            output_img = util.tensor2img(output)  # uint8

            LQ_ = util.tensor2img(visuals["Input"].squeeze())  # uint8
            restorer_ = util.tensor2img(visuals["reg_pred"].squeeze())
            if need_GT:
                GT_ = util.tensor2img(visuals["GT"].squeeze())  # uint8

        suffix = opt["suffix"] or ""
        util.save_img(output_img, os.path.join(dataset_dir, img_name + suffix + ".png"))
        util.save_img(LQ_, os.path.join(dataset_dir, img_name + "_LQ.png"))
        util.save_img(restorer_, os.path.join(dataset_dir, img_name + "_restorer.png"))
        if need_GT:
            util.save_img(GT_, os.path.join(dataset_dir, img_name + "_HQ.png"))

        if need_GT:
            gt_img = GT_ / 255.0
            restorer_img = restorer_ / 255.0
            sr_img = output_img / 255.0

            restorer_psnr = util.calculate_psnr(restorer_img * 255, gt_img * 255)
            psnr = util.calculate_psnr(sr_img * 255, gt_img * 255)
            ssim = util.calculate_ssim(sr_img * 255, gt_img * 255)
            lp_score = lpips_fn(
                GT.to(device) * 2 - 1, output.to(device) * 2 - 1).squeeze().item()

            test_results["psnr"].append(psnr)
            test_results["ssim"].append(ssim)
            test_results["lpips"].append(lp_score)

            logger.info(
                "img{:3d}:{:15s} - PSNR: {:.6f} dB; SSIM: {:.6f}; LPIPS: {:.6f}; Restorer-PSNR: {:.6f}.".format(
                    i, img_name, psnr, ssim, lp_score, restorer_psnr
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
