"""Setup shared by train_restorer.py and train_diffusion.py."""
import argparse
import logging
import math
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.utils.data import Subset

import options as option
import utils as util
from data import create_dataloader, create_dataset
from data.data_sampler import DistIterSampler


def init_dist(backend="nccl"):
    """initialization for distributed training (torchrun)"""
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend=backend, timeout=timedelta(seconds=3600))


def setup():
    """Parse the options, start distributed training if requested, seed and create loggers.

    Returns (opt, rank, world_size, logger, tb_logger); rank is -1 without distributed
    training, and tb_logger is None unless `use_tb_logger` is set (on rank <= 0).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=str, required=True, help="Path to the options YAML file.")
    parser.add_argument("--launcher", choices=["none", "pytorch"], default="none", help="job launcher")
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt = option.dict_to_nonedict(opt)  # returns None for missing keys

    #### distributed training settings
    if args.launcher == "none":
        opt["dist"] = False
        rank, world_size = -1, 1
        print("Disabled distributed training.")
    else:
        opt["dist"] = True
        init_dist()
        world_size = dist.get_world_size()
        rank = dist.get_rank()

    #### random seed (different per rank, so the ranks draw different samples)
    seed = opt["train"]["manual_seed"]
    if seed is not None:
        util.set_random_seed(seed + max(rank, 0))
    torch.backends.cudnn.benchmark = True

    #### mkdir and loggers
    tb_logger = None
    if rank <= 0:
        util.mkdir_and_rename(opt["path"]["experiments_root"])  # rename experiment folder if exists
        util.mkdirs(
            path
            for key, path in opt["path"].items()
            if key not in ("experiments_root", "timestamp") and "pretrain_model" not in key
        )
        util.setup_logger("base", opt["path"]["log"], "train_" + opt["name"], level=logging.INFO, screen=False, tofile=True)
        util.setup_logger("val", opt["path"]["log"], "val_" + opt["name"], level=logging.INFO, screen=False, tofile=True)
        logger = logging.getLogger("base")
        logger.info(option.dict2str(opt))
        if opt["use_tb_logger"]:
            from torch.utils.tensorboard import SummaryWriter
            tb_logger = SummaryWriter(log_dir=os.path.join(opt["path"]["experiments_root"], "tb_logger"))
    else:
        util.setup_logger("base", opt["path"]["log"], "train", level=logging.INFO, screen=False)
        logger = logging.getLogger("base")

    return opt, rank, world_size, logger, tb_logger


def create_loaders(opt, rank, world_size, logger):
    """Returns (train_loader, train_sampler, val_loader, total_epochs).

    With distributed training each epoch is enlarged `dataset_ratio` times (DistIterSampler).
    Validation uses the first `n_sample` images of the val set.
    """
    total_iters = int(opt["train"]["niter"])
    train_opt, val_opt = opt["datasets"]["train"], opt["datasets"]["val"]

    train_set = create_dataset(train_opt, split="train")
    train_size = int(math.ceil(len(train_set) / train_opt["batch_size"]))
    if opt["dist"]:
        dataset_ratio = opt["dataset_ratio"] or 1
        train_sampler = DistIterSampler(train_set, world_size, rank, dataset_ratio)
        total_epochs = int(math.ceil(total_iters / (train_size * dataset_ratio)))
    else:
        train_sampler = None
        total_epochs = int(math.ceil(total_iters / train_size))
    train_loader = create_dataloader(train_set, train_opt, opt, train_sampler)

    val_set = create_dataset(val_opt, split="val")
    val_set = Subset(val_set, range(min(val_opt["n_sample"] or len(val_set), len(val_set))))
    val_loader = create_dataloader(val_set, val_opt, opt, None)

    if rank <= 0:
        logger.info("Number of train images: {:,d}, iters: {:,d}".format(len(train_set), train_size))
        logger.info("Total epochs needed: {:d} for iters {:,d}".format(total_epochs, total_iters))
        logger.info("Number of val images in [{:s}]: {:d}".format(val_opt["name"], len(val_set)))
    return train_loader, train_sampler, val_loader, total_epochs


def log_train(model, epoch, current_step, logger, tb_logger):
    message = "<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> ".format(epoch, current_step, model.get_current_learning_rate())
    for k, v in model.get_current_log().items():
        message += "{:s}: {:.4e} ".format(k, v)
        if tb_logger is not None:
            tb_logger.add_scalar(k, v, current_step)
    logger.info(message)


def finish(opt, model, rank, logger, tb_logger):
    if rank <= 0:
        logger.info("Saving the final model.")
        model.save("latest")
        logger.info("End of training.")
        if tb_logger is not None:
            tb_logger.close()
    if opt["dist"]:
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()
