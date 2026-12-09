import argparse
import logging
import math
import os
import random
import sys
import copy

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Subset
from tqdm import tqdm
# from IPython import embed

# import open_clip

import options as option
from models import create_model

sys.path.insert(0, "../../")
# import open_clip
import utils as util
from data import create_dataloader, create_dataset
from data.build_testsets import get_testsets
from data.data_sampler import DistIterSampler

from data.util import bgr2ycbcr
from datetime import timedelta
# torch.autograd.set_detect_anomaly(True)

def init_dist(backend="nccl", **kwargs):
    """ initialization for distributed training"""
    # if mp.get_start_method(allow_none=True) is None:
    if (
        mp.get_start_method(allow_none=True) != "spawn"
    ):  # Return the name of start method used for starting processes
        mp.set_start_method("spawn", force=True)  ##'spawn' is the default on Windows
    rank = int(os.environ["RANK"])  # system env process ranks
    num_gpus = torch.cuda.device_count()  # Returns the number of GPUs available
    torch.cuda.set_device(rank % num_gpus)
    dist.init_process_group(
        backend=backend, timeout=timedelta(seconds=3600), **kwargs
    )  # Initializes the default distributed process group

def run_val_inference_dynamic_tiles(
    model,
    LQ,
    GT,
    deg_type,
    max_num_of_pixels: int,
    tile_size: int,
):
    """
    Dynamically split large images into fixed-size tiles (with padding)
    to avoid OOM while matching training distribution.

    LQ, GT: (B, C, H, W)
    """
    assert LQ.dim() == 4 and GT.dim() == 4, \
        f"Expected 4D tensors, got {LQ.shape}, {GT.shape}"

    B, C, H, W = LQ.shape

    # ---- small image: no tiling ----
    if H*W <= max_num_of_pixels:
        model.feed_data(LQ, GT, deg_type=deg_type)
        with torch.no_grad():
            model.test()
        visuals = model.get_current_visuals()
        return (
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
            # print(h_start, h_end, w_start, w_end)

            hs = slice(h_start, h_end)
            ws = slice(w_start, w_end)

            LQ_t = LQ_pad[:, :, hs, ws]
            GT_t = GT_pad[:, :, hs, ws]

            model.feed_data(LQ_t, GT_t, deg_type=deg_type)
            with torch.no_grad():
                model.test()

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
        util.tensor2img(out_full),
        util.tensor2img(LQ.squeeze()),
        util.tensor2img(GT.squeeze()),
    )

def main():
    #### setup options of three networks
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=str, help="Path to option YMAL file.")
    parser.add_argument(
        "--launcher", choices=["none", "pytorch"], default="none", help="job launcher"
    )
    parser.add_argument("--local-rank", type=int, default=0)
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt_ff = option.simple_parse(opt['reg_restorer_opt'])
    opt_ff["gpu_ids"] = opt["gpu_ids"]

    # convert to NoneDict, which returns None for missing keys
    opt = option.dict_to_nonedict(opt)

    # choose small opt for SFTMD test, fill path of pre-trained model_F
    #### set random seed
    seed = opt["train"]["manual_seed"]

    #### distributed training settings
    if args.launcher == "none":  # disabled distributed training
        opt["dist"] = False
        opt["dist"] = False
        rank = -1
        print("Disabled distributed training.")
    else:
        opt_ff["dist"] = True
        opt["dist"] = True
        opt["dist"] = True
        init_dist()
        world_size = (
            torch.distributed.get_world_size()
        )  # Returns the number of processes in the current process group
        rank = torch.distributed.get_rank()  # Returns the rank of current process group
        util.set_random_seed(seed)

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    #### loading resume state if exists
    if opt["path"].get("resume_state", None):
        # distributed resuming: all load into default GPU
        device_id = torch.cuda.current_device()
        resume_state = torch.load(
            opt["path"]["resume_state"],
            map_location=lambda storage, loc: storage.cuda(device_id),
        )
        option.check_resume(opt, resume_state["iter"])  # check resume options
    else:
        resume_state = None

    #### mkdir and loggers
    if rank <= 0:  # normal training (rank -1) OR distributed training (rank 0-7)
        if resume_state is None:
            # Predictor path
            util.mkdir_and_rename(
                opt["path"]["experiments_root"]
            )  # rename experiment folder if exists
            util.mkdirs(
                (
                    path
                    for key, path in opt["path"].items()
                    if not key == "experiments_root"
                    and not key == "timestamp"
                    and "pretrain_model" not in key
                    and "resume" not in key
                    and "daclip" not in key
                )
            )

        # config loggers. Before it, the log will not work
        util.setup_logger(
            "base",
            opt["path"]["log"],
            "train_" + opt["name"],
            level=logging.INFO,
            screen=False,
            tofile=True,
        )
        util.setup_logger(
            "val",
            opt["path"]["log"],
            "val_" + opt["name"],
            level=logging.INFO,
            screen=False,
            tofile=True,
        )
        logger = logging.getLogger("base")
        logger.info(option.dict2str(opt))
        # tensorboard logger
        if opt["use_tb_logger"] and "debug" not in opt["name"]:
            version = float(torch.__version__[0:3])
            if version >= 1.1:  # PyTorch 1.1
                from torch.utils.tensorboard import SummaryWriter
            else:
                logger.info(
                    "You are using PyTorch {}. Tensorboard will use [tensorboardX]".format(
                        version
                    )
                )
                from tensorboardX import SummaryWriter
            tb_logger = SummaryWriter(log_dir=f"{opt['path']['experiments_root']}/tb_logger/")
    else:
        util.setup_logger(
            "base", opt["path"]["log"], "train", level=logging.INFO, screen=False
        )
        logger = logging.getLogger("base")


    #### create train and val dataloader
    dataset_ratio = opt['dataset_ratio']  # enlarge the size of each epoch
    for phase, dataset_opt in opt["datasets"].items():
        if phase == "train":
            train_set = create_dataset(dataset_opt, split=phase)
            train_size = int(math.ceil(len(train_set) / dataset_opt["batch_size"]))
            total_iters = int(opt["train"]["niter"])
            total_epochs = int(math.ceil(total_iters / train_size))
            print(f"total epochs: {total_epochs}")
            if opt["dist"]:
                train_sampler = DistIterSampler(
                    train_set, world_size, rank, dataset_ratio
                )
                total_epochs = int(
                    math.ceil(total_iters / (train_size * dataset_ratio))
                )
            else:
                train_sampler = None
            train_loader = create_dataloader(train_set, dataset_opt, opt, train_sampler)
            if rank <= 0:
                logger.info(
                    "Number of train images: {:,d}, iters: {:,d}".format(
                        len(train_set), train_size
                    )
                )
                logger.info(
                    "Total epochs needed: {:d} for iters {:,d}".format(
                        total_epochs, total_iters
                    )
                )
        elif phase == "val":
            testset_config = "options/eval5d.yaml"
            # val_set = get_testsets(testset_config, process_mode='val')
            val_set = create_dataset(dataset_opt, split=phase)
            val_set = Subset(val_set, range(min(40, len(val_set))))
            print(f"Number of val images: {min(40, len(val_set))}")
            val_loader = create_dataloader(val_set, dataset_opt, opt, None)
            if rank <= 0:
                logger.info(
                    "Number of val images in [{:s}]: {:d}".format(
                        dataset_opt["name"], len(val_set)
                    )
                )
        else:
            raise NotImplementedError("Phase [{:s}] is not recognized.".format(phase))
    assert train_loader is not None
    assert val_loader is not None

    #### create model
    model = create_model(opt, opt_ff=opt_ff)
    device = model.device

    #### resume training
    if resume_state:
        logger.info(
            "Resuming training from epoch: {}, iter: {}.".format(
                resume_state["epoch"], resume_state["iter"]
            )
        )

        start_epoch = resume_state["epoch"]
        current_step = resume_state["iter"]
        model.resume_training(resume_state)  # handle optimizers and schedulers
    else:
        current_step = 0
        start_epoch = 0

    sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"], eps=opt["sde"]["eps"], k=opt["sde"]["k"], device=device)
    sde.set_model(model.model)

    scale = opt['degradation']['scale']

    #### training
    logger.info(
        "Start training from epoch: {:d}, iter: {:d}".format(start_epoch, current_step)
    )

    best_psnr = 0.0
    best_iter = 0
    error = mp.Value('b', False)
    
    val_use_tiling = opt['train']['val_use_tiling']
    for epoch in range(start_epoch, total_epochs + 1):
        if opt["dist"]:
            train_sampler.set_epoch(epoch)
        for _, train_data in tqdm(enumerate(train_loader), total=len(train_loader)):
            current_step += 1

            LQ, GT, deg_type = train_data["LQ"], train_data["GT"], train_data["type"]

            timesteps, states = sde.generate_random_states(x0=GT, mu=LQ)

            model.feed_data(states, LQ, GT, deg_type=deg_type) # xt, mu, x0
            # model.feed_data(states, LQ, GT) # xt, mu, x0
            model.optimize_parameters(current_step, timesteps, sde)
            model.update_learning_rate(
                current_step, warmup_iter=opt["train"]["warmup_iter"]
            )

            if current_step % opt["logger"]["print_freq"] == 0:
                logs = model.get_current_log()
                message = "<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> ".format(
                    epoch, current_step, model.get_current_learning_rate()
                )
                for k, v in logs.items():
                    message += "{:s}: {:.4e} ".format(k, v)
                    # tensorboard logger
                    if opt["use_tb_logger"] and "debug" not in opt["name"]:
                        if rank <= 0:
                            tb_logger.add_scalar(k, v, current_step)
                if rank <= 0:
                    logger.info(message)

            # validation, to produce ker_map_list(fake)
            if current_step % opt["train"]["val_freq"] == 0 and rank <= 0:
                avg_psnr = 0.0
                avg_psnr_fs = 0.0
                idx = 0
                for _, val_data in enumerate(val_loader):
                    torch.cuda.empty_cache()
                    LQ, GT, deg_type = val_data["LQ"], val_data["GT"], val_data["type"]
                    h, w = LQ.shape[2], LQ.shape[3]
                    if deg_type[0] == 'motion-blurry' and val_use_tiling:
                        new_h = h - (h % 32)
                        new_w = w - (w % 32)
                    else:
                        new_h = h - (h % 16)
                        new_w = w - (w % 16)

                    LQ = LQ[:, :, :new_h, :new_w]
                    GT = GT[:, :, :new_h, :new_w]

                    if deg_type[0] == 'motion-blurry' and val_use_tiling:
                    # if deg_type[0] == 'none':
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
                            model.feed_data(noisy_state, LQ_q, GT_q, text_context=degra_context, image_context=image_context, deg_type=deg_type)
                            # model.feed_data(noisy_state, LQ, GT) # xt, mu, x0
                            model.test(sde)
                            visuals = model.get_current_visuals()

                            output = util.tensor2img(visuals["Output"].squeeze())  # uint8
                            outputs.append(output)
                            FSs.append(util.tensor2img(visuals["FS"].squeeze()))
                        top = np.concatenate([outputs[0], outputs[1]], axis=1)      # concatenate width
                        bottom = np.concatenate([outputs[2], outputs[3]], axis=1)   # concatenate width
                        output = np.concatenate([top, bottom], axis=0)          # concatenate height
                        top_fs = np.concatenate([FSs[0], FSs[1]], axis=1)      # concatenate width
                        bottom_fs = np.concatenate([FSs[2], FSs[3]], axis=1)   # concatenate width
                        fs_img = np.concatenate([top_fs, bottom_fs], axis=0)          # concatenate height
                    else:
                        noisy_state = sde.noise_state(LQ)

                        # valid Predictor
                        model.feed_data(noisy_state, LQ, GT, deg_type=deg_type)
                        # model.feed_data(noisy_state, LQ, GT) # xt, mu, x0
                        model.test(sde)
                        visuals = model.get_current_visuals()

                        output = util.tensor2img(visuals["Output"].squeeze())  # uint8
                        fs_img = util.tensor2img(model.FS.squeeze())

                    gt_img = util.tensor2img(GT.squeeze())  # uint8
                    lq_img = util.tensor2img(LQ.squeeze())

                    util.save_img(output, f"{opt['path']['experiments_root']}/val_images/{idx}_{deg_type[0]}_SR.png")
                    util.save_img(gt_img, f"{opt['path']['experiments_root']}/val_images/{idx}_{deg_type[0]}_GT.png")
                    util.save_img(lq_img, f"{opt['path']['experiments_root']}/val_images/{idx}_{deg_type[0]}_LQ.png")
                    util.save_img(fs_img, f'{opt["path"]["experiments_root"]}/val_images/{idx}_{deg_type[0]}_FS.png')

                    # calculate PSNR
                    avg_psnr += util.calculate_psnr(output, gt_img)
                    avg_psnr_fs += util.calculate_psnr(fs_img, gt_img)
                    idx += 1

                    if idx > 99:
                        break

                avg_psnr = avg_psnr / idx
                avg_psnr_fs = avg_psnr_fs / idx

                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    best_iter = current_step

                # log
                logger.info("# Validation # PSNR: {:.6f}, FS-PSNR: {:.6f}, Best PSNR: {:.6f}| Iter: {}".format(avg_psnr, avg_psnr_fs, best_psnr, best_iter))
                logger_val = logging.getLogger("val")  # validation logger
                logger_val.info(
                    "<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}, FS-PSNR: {:.6f}".format(
                        epoch, current_step, avg_psnr, avg_psnr_fs
                    )
                )
                print("<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}, FS-PSNR: {:.6f}".format(
                        epoch, current_step, avg_psnr, avg_psnr_fs
                    ))
                # tensorboard logger
                if opt["use_tb_logger"] and "debug" not in opt["name"]:
                    tb_logger.add_scalar("psnr", avg_psnr, current_step)

            if error.value:
                sys.exit(0)
            #### save models and training states
            if current_step % opt["logger"]["save_checkpoint_freq"] == 0:
                if rank <= 0:
                    logger.info("Saving models and training states.")
                    model.save(current_step)
                    # model.save_training_state(epoch, current_step)

            if current_step > total_iters:
                break

    if rank <= 0:
        logger.info("Saving the final model.")
        model.save("latest")
        logger.info("End of Predictor and Corrector training.")
        tb_logger.close()

    if opt["dist"]:
        dist.barrier(device_ids=[torch.cuda.current_device()])  # optional, ensures all processes reach the end
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
