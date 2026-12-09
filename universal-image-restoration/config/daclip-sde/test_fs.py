import argparse
import logging
import os.path
import sys
import time
from collections import OrderedDict
from tqdm import tqdm
import torchvision.utils as tvutils
import yaml
import numpy as np
import torch
import lpips
import matplotlib.pyplot as plt

import options as option
from models import create_model
from models.classifier_model import DegradationClassifierResnet, DegradationClassifier

sys.path.insert(0, "../../")
import utils as util
from data import create_dataloader, create_dataset
from data.util import bgr2ycbcr

from visualization.plot_feat import plot_features

#### options
parser = argparse.ArgumentParser()
parser.add_argument("--opt", type=str, required=True, help="Path to options YMAL file.")
parser.add_argument("--dataset_path", type=str, default='options/test_dataset.yml', help="Path to dataset YMAL file.")
parser.add_argument("--remove_deg", type=str, default=None, help="Remove degradation type.")
args = parser.parse_args()
opt = option.parse(args.opt, is_train=False)
opt = option.dict_to_nonedict(opt)
opt_ff = option.simple_parse(opt['reg_restorer_opt'])
opt_ff["gpu_ids"] = opt["gpu_ids"]

opt = option.dict_to_nonedict(opt)

if opt.get("manual_seed") is not None:
    seed = int(opt["manual_seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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

# os.system("rm ./result")
# os.symlink(os.path.join(opt["path"]["results_root"], ".."), "./result")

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
model = create_model(opt, opt_ff=opt_ff)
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

# sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"], eps=opt["sde"]["eps"], k=opt["sde"]["k"], device=device)
sde = util.IRSDE(**opt["sde"], device=device)
sde.set_model(model.model)
lpips_fn = lpips.LPIPS(net='alex').to(device)

scale = opt['degradation']['scale']
sampling_mode = opt["sde"]["sampling_mode"]

all_deg_feats = {}
FS_time = []
SS_time = []
for test_loader in test_loaders:
    test_set_name = test_loader.dataset.opt["name"]  # path opt['']
    logger.info("\nTesting [{:s}]...".format(test_set_name))
    test_start_time = time.time()
    dataset_dir = os.path.join(opt["path"]["results_root"], test_set_name)

    util.mkdir(dataset_dir)

    test_results = OrderedDict()
    test_results["psnr"] = []
    test_results["ssim"] = []
    test_results["lpips"] = []
    test_times = []
    deg_feats = []
    for i, test_data in enumerate(tqdm(test_loader, desc=test_set_name, dynamic_ncols=True)):
        # if i >= 20:
        #     break
        if opt.get("max_test_images") and i >= opt["max_test_images"]:
            break
        single_img_psnr = []
        single_img_ssim = []
        need_GT = False if test_loader.dataset.opt.get("dataroot_GT", None) is None else True
        img_path = test_data["GT_path"][0] if need_GT else test_data["LQ_path"][0]
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        #### input dataset_LQ
        LQ, GT, FS = test_data["LQ"], test_data.get("GT", None), test_data.get("FS", None)
        deg_type = [test_set_name]

        h, w = LQ.shape[2], LQ.shape[3]
        new_h = h - (h % 16)
        new_w = w - (w % 16)

        if dc_model is not None:
            with torch.no_grad():
                logits = dc_model(LQ.to(device))
            pred_deg = torch.argmax(logits, dim=1).cpu().item()
            deg_type = [deg_list[pred_deg]]
            if deg_list[pred_deg] != test_set_name:
                print(f"Image {img_name} is misclassified as {deg_list[pred_deg]}, but it is actually {test_set_name}")
        else:
            deg_type = [test_set_name] if args.remove_deg is None else [args.remove_deg]
        
        use_tiling = opt['use_tiling']
        max_num_of_pixels = 300000
        if h*w > max_num_of_pixels and use_tiling:
            new_h = h - (h % 32)
            new_w = w - (w % 32)
        else:
            new_h = h - (h % 16)
            new_w = w - (w % 16)

        LQ = LQ[:, :, :new_h, :new_w]
        if need_GT:
            GT = GT[:, :, :new_h, :new_w]
        # torch.cuda.reset_peak_memory_stats()

        if h*w > max_num_of_pixels and use_tiling:
            h_half, w_half = new_h // 2, new_w // 2
            LQ_quads = [
                LQ[:, :, :h_half, :w_half],   # top-left
                LQ[:, :, :h_half, w_half:],   # top-right
                LQ[:, :, h_half:, :w_half],   # bottom-left
                LQ[:, :, h_half:, w_half:]    # bottom-right
            ]
            GT_quads = [
                GT[:, :, :h_half, :w_half],
                GT[:, :, :h_half, w_half:],
                GT[:, :, h_half:, :w_half],
                GT[:, :, h_half:, w_half:]
            ]
            outputs = []
            FSs = []

            for LQ_q, GT_q in zip(LQ_quads, GT_quads):
                noisy_state = sde.noise_state(LQ_q)
                # valid Predictor
                model.feed_data(noisy_state, LQ_q, GT_q, deg_type=deg_type)
                # model.feed_data(noisy_state, LQ, GT) # xt, mu, x0
                model.test(sde)
                visuals = model.get_current_visuals(need_GT)

                output = util.tensor2img(visuals["Output"].squeeze())  # uint8  (H, W, C)
                outputs.append(output)
                FSs.append(util.tensor2img(visuals["FS"].squeeze()))
            top = np.concatenate([outputs[0], outputs[1]], axis=1)      # concatenate width
            bottom = np.concatenate([outputs[2], outputs[3]], axis=1)   # concatenate width
            output = np.concatenate([top, bottom], axis=0)          # concatenate height
            output = torch.tensor(output, dtype=torch.float32).permute(2, 0, 1)
            output = output[[2, 1, 0], :, :] / 255
            
            top_fs = np.concatenate([FSs[0], FSs[1]], axis=1)      # concatenate width
            bottom_fs = np.concatenate([FSs[2], FSs[3]], axis=1)   # concatenate width
            fs_img = np.concatenate([top_fs, bottom_fs], axis=0)          # concatenate height

            output_img = util.tensor2img(output.detach().squeeze())
            LQ_        = util.tensor2img(LQ.detach().clone().squeeze())
            GT_        = util.tensor2img(GT.detach().clone().squeeze())
            FS_        = util.tensor2img(torch.tensor(fs_img).squeeze())
        else:
            noisy_state = sde.noise_state(LQ)

            # valid Predictor
            model.feed_data(noisy_state, LQ, GT, deg_type=deg_type)
            # model.feed_data(noisy_state, LQ, GT) # xt, mu, x0
            model.test(sde, img_name=img_name)
            visuals = model.get_current_visuals(need_GT)
            output = visuals["Output"].squeeze()
            output_img = util.tensor2img(output)  # uint8
            
            LQ_ = util.tensor2img(visuals["Input"].squeeze())  # uint8
            FS_ = util.tensor2img(visuals["FS"].squeeze())
            if need_GT:
                GT_ = util.tensor2img(visuals["GT"].squeeze())  # uint8

        FS_time.append(model.time_measure["fs_time"])
        SS_time.append(model.time_measure["generation_time"])

        total_peak_bytes = torch.cuda.max_memory_allocated() 
        reserved_bytes = torch.cuda.max_memory_reserved()

        # print(f"Actual Tensor Usage: {total_peak_bytes / 1024**3:.2f} GB")
        # print(f"Total GPU Reserved: {reserved_bytes / 1024**3:.2f} GB")
        # if len(FS_time) == 100:
        #     print("FS_time: ", np.mean(FS_time))
        #     print("SS_time: ", np.mean(SS_time))
        # emb_1d = model.model.module.emb_1d.cpu().detach()
        # emb_2d = model.model.module.emb_2d.cpu().detach().to(torch.float32)
        # feat = emb_2d[0]  # remove batch dimension → (512, 60, 40)

        # plt.figure(figsize=(10, 2))
        # for i in range(4):  # show first 16 channels
        #     plt.subplot(1, 4, i+1)
        #     plt.imshow(feat[i].detach().cpu(), cmap="plasma")   # [viridis, ]
        #     plt.axis("off")
        # plt.tight_layout()
        # # plt.show()
        # plt.savefig(f"visualization/2d_emb/emb_2d_{test_set_name}_{img_name}.png", dpi=300, transparent=True)
        # print(emb_2d.shape)
        # deg_feats.append(emb_1d.squeeze(dim=1))

        if not opt.get("skip_save_img"):
            suffix = opt["suffix"]
            if suffix:
                save_img_path = os.path.join(dataset_dir, img_name + suffix + ".png")
            else:
                save_img_path = os.path.join(dataset_dir, img_name + ".png")
            util.save_img(output_img, save_img_path)

            # remove it if you only want to save output images
            LQ_img_path = os.path.join(dataset_dir, img_name + "_LQ.png")
            FS_img_path = os.path.join(dataset_dir, img_name + "_FS.png")
            util.save_img(LQ_, LQ_img_path)
            util.save_img(FS_, FS_img_path)
            if need_GT:
                GT_img_path = os.path.join(dataset_dir, img_name + "_HQ.png")
                util.save_img(GT_, GT_img_path)

        if need_GT:
            gt_img = GT_ / 255.0
            fs_img = FS_ / 255.0
            sr_img = output_img / 255.0

            fs_psnr = util.calculate_psnr(fs_img * 255, gt_img * 255)
            psnr = util.calculate_psnr(sr_img * 255, gt_img * 255)
            ssim = util.calculate_ssim(sr_img * 255, gt_img * 255)
            lp_score = lpips_fn(
                GT.to(device) * 2 - 1, output.to(device) * 2 - 1).squeeze().item()

            test_results["psnr"].append(psnr)
            test_results["ssim"].append(ssim)
            test_results["lpips"].append(lp_score)

            logger.info(
                "img{:3d}:{:15s} - PSNR: {:.6f} dB; SSIM: {:.6f}; LPIPS: {:.6f}; FS_PSNR: {:.6f}.".format(
                    i, img_name, psnr, ssim, lp_score, fs_psnr
                )
            )

            if opt.get("diag_gap"):
                # Characterize the diffusion-vs-GT PSNR deficit: is it a removable
                # global bias/gain (brightness/contrast/color), or genuine trajectory error?
                out_f = output_img.astype(np.float64)   # 0-255
                gt_f  = GT_.astype(np.float64)

                def affine_fit(x, y):
                    xm, ym = x.mean(), y.mean()
                    denom = ((x - xm) ** 2).sum()
                    a = ((x - xm) * (y - ym)).sum() / denom if denom > 0 else 1.0
                    return a, ym - a * xm

                # global scalar affine (brightness + contrast only)
                a_g, b_g = affine_fit(out_f.reshape(-1), gt_f.reshape(-1))
                corr_g = np.clip(a_g * out_f + b_g, 0, 255)
                psnr_ag = util.calculate_psnr(corr_g, gt_f)

                # per-channel affine (adds color/gain-per-channel)
                corr_c = np.empty_like(out_f)
                for c in range(out_f.shape[2]):
                    a_c, b_c = affine_fit(out_f[..., c].reshape(-1), gt_f[..., c].reshape(-1))
                    corr_c[..., c] = a_c * out_f[..., c] + b_c
                psnr_ac = util.calculate_psnr(np.clip(corr_c, 0, 255), gt_f)

                mean_bias = out_f.mean() - gt_f.mean()
                ch_bias = [out_f[..., c].mean() - gt_f[..., c].mean() for c in range(out_f.shape[2])]
                logger.info(
                    "   [diag] mean_bias={:+.3f} ch_bias=[{:+.2f},{:+.2f},{:+.2f}] gain_g={:.4f} | "
                    "PSNR raw={:.4f} affine_global={:.4f} affine_perch={:.4f} FS={:.4f} | "
                    "recovered_global={:+.4f}dB recovered_perch={:+.4f}dB (gap_to_FS={:+.4f}dB)".format(
                        mean_bias, ch_bias[0], ch_bias[1], ch_bias[2], a_g,
                        psnr, psnr_ag, psnr_ac, fs_psnr,
                        psnr_ag - psnr, psnr_ac - psnr, fs_psnr - psnr
                    )
                )
        else:
            logger.info(img_name)

    all_deg_feats[test_set_name] = deg_feats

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

# plot_features(all_deg_feats)