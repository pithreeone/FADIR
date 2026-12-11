"""Stage 2: train the fidelity-aware diffusion model on top of the frozen Stage-1 restorer."""
import logging

import torch
from tqdm import tqdm

import options as option
import utils as util
from models import create_model
from utils.train_utils import create_loaders, finish, log_train, setup


def validate(model, sde, val_loader, val_dir):
    avg_psnr = avg_psnr_restorer = 0.0
    for idx, val_data in enumerate(val_loader):
        torch.cuda.empty_cache()
        LQ, GT, deg_type = val_data["LQ"], val_data["GT"], val_data["type"]
        # crop to a multiple of the network stride
        h, w = LQ.shape[2], LQ.shape[3]
        LQ = LQ[:, :, :h - (h % 16), :w - (w % 16)]
        GT = GT[:, :, :h - (h % 16), :w - (w % 16)]

        model.feed_data(sde.noise_state(LQ), LQ, GT, deg_type=deg_type)
        model.test(sde)
        visuals = model.get_current_visuals()
        output = util.tensor2img(visuals["Output"])
        restorer_img = util.tensor2img(visuals["reg_pred"])
        gt_img = util.tensor2img(GT)

        util.save_img(output, f"{val_dir}/{idx}_{deg_type[0]}_SR.png")
        util.save_img(gt_img, f"{val_dir}/{idx}_{deg_type[0]}_GT.png")
        util.save_img(util.tensor2img(LQ), f"{val_dir}/{idx}_{deg_type[0]}_LQ.png")
        util.save_img(restorer_img, f"{val_dir}/{idx}_{deg_type[0]}_restorer.png")
        avg_psnr += util.calculate_psnr(output, gt_img)
        avg_psnr_restorer += util.calculate_psnr(restorer_img, gt_img)
    return avg_psnr / len(val_loader), avg_psnr_restorer / len(val_loader)


def main():
    opt, rank, world_size, logger, tb_logger = setup()
    opt_restorer = option.simple_parse(opt['restorer_opt'])
    opt_restorer["gpu_ids"] = opt["gpu_ids"]
    train_loader, train_sampler, val_loader, total_epochs = create_loaders(opt, rank, world_size, logger)
    total_iters = int(opt["train"]["niter"])

    model = create_model(opt, opt_restorer=opt_restorer)
    sde = util.IRSDE(**opt["sde"], device=model.device)
    sde.set_model(model.model)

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
            timesteps, states = sde.generate_random_states(x0=GT, mu=LQ)
            model.feed_data(states, LQ, GT, deg_type=deg_type)  # xt, mu, x0
            model.optimize_parameters(timesteps, sde)
            model.update_learning_rate(current_step, warmup_iter=opt["train"]["warmup_iter"])

            if current_step % opt["logger"]["print_freq"] == 0 and rank <= 0:
                log_train(model, epoch, current_step, logger, tb_logger)

            # validation
            if current_step % opt["train"]["val_freq"] == 0 and rank <= 0:
                avg_psnr, avg_psnr_restorer = validate(model, sde, val_loader, opt["path"]["val_images"])
                if avg_psnr > best_psnr:
                    best_psnr, best_iter = avg_psnr, current_step
                logger.info("# Validation # PSNR: {:.6f}, Restorer-PSNR: {:.6f}, Best PSNR: {:.6f}| Iter: {}".format(
                    avg_psnr, avg_psnr_restorer, best_psnr, best_iter))
                logging.getLogger("val").info("<epoch:{:3d}, iter:{:8,d}, psnr: {:.6f}, Restorer-PSNR: {:.6f}".format(
                    epoch, current_step, avg_psnr, avg_psnr_restorer))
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
