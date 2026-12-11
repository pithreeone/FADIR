"""Stage 1: train the regression restorer (DA-FiLM U-Net)."""
import logging

import torch
from tqdm import tqdm

import utils as util
from models import create_model
from utils.train_utils import create_loaders, finish, log_train, setup


def validate(model, val_loader, val_dir):
    avg_psnr = 0.0
    for idx, val_data in enumerate(val_loader):
        torch.cuda.empty_cache()
        LQ, GT, deg_type = val_data["LQ"], val_data["GT"], val_data["type"]
        model.feed_data(LQ, GT, deg_type=deg_type)
        model.test()
        output = util.tensor2img(model.get_current_visuals()["Output"])
        gt_img = util.tensor2img(GT)

        util.save_img(output, f"{val_dir}/{idx}_{deg_type[0]}_SR.png")
        util.save_img(gt_img, f"{val_dir}/{idx}_{deg_type[0]}_GT.png")
        util.save_img(util.tensor2img(LQ), f"{val_dir}/{idx}_{deg_type[0]}_LQ.png")
        avg_psnr += util.calculate_psnr(output, gt_img)
    return avg_psnr / len(val_loader)


def main():
    opt, rank, world_size, logger, tb_logger = setup()
    train_loader, train_sampler, val_loader, total_epochs = create_loaders(opt, rank, world_size, logger)
    total_iters = int(opt["train"]["niter"])

    model = create_model(opt)

    #### training
    current_step = 0
    best_psnr, best_iter = 0.0, 0
    logger.info("Start training from epoch: 0, iter: 0")
    for epoch in range(total_epochs + 1):
        if opt["dist"]:
            train_sampler.set_epoch(epoch)
        for train_data in tqdm(train_loader, disable=rank > 0):
            current_step += 1
            if current_step > total_iters:
                break

            LQ, GT, deg_type = train_data["LQ"], train_data["GT"], train_data["type"]
            model.feed_data(LQ, GT, deg_type=deg_type)
            model.optimize_parameters()
            # cosine annealing to eta_min over lr_max_niter iterations, then constant
            if current_step <= opt['train']['lr_max_niter']:
                model.update_learning_rate(current_step, warmup_iter=opt["train"]["warmup_iter"])

            if current_step % opt["logger"]["print_freq"] == 0 and rank <= 0:
                log_train(model, epoch, current_step, logger, tb_logger)

            # validation
            if current_step % opt["train"]["val_freq"] == 0 and rank <= 0:
                avg_psnr = validate(model, val_loader, opt["path"]["val_images"])
                if avg_psnr > best_psnr:
                    best_psnr, best_iter = avg_psnr, current_step
                logger.info("# Validation # PSNR: {:.6f}, Best PSNR: {:.6f}| Iter: {}".format(avg_psnr, best_psnr, best_iter))
                logging.getLogger("val").info("<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}".format(epoch, current_step, avg_psnr))
                if tb_logger is not None:
                    tb_logger.add_scalar("psnr", avg_psnr, current_step)

            #### save models
            if current_step % opt["logger"]["save_checkpoint_freq"] == 0 and rank <= 0:
                logger.info("Saving models.")
                model.save(current_step)
        if current_step > total_iters:
            break

    finish(opt, model, rank, logger, tb_logger)


if __name__ == "__main__":
    main()
