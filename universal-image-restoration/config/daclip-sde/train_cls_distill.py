import argparse
import logging
import math
import os
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import options as option
from models.classifier_model import DegradationClassifierResnet, DegradationClassifier

import utils as util
from data import create_dataloader, create_dataset

from datetime import timedelta

def main():
    #### setup options of three networks
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=str, help="Path to option YMAL file.")
    parser.add_argument("--local-rank", type=int, default=0)
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)

    # convert to NoneDict, which returns None for missing keys
    opt = option.dict_to_nonedict(opt)
    gpu_id = opt["gpu_ids"][0]
    device = f"cuda"

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    #### mkdir and loggers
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

    #### create train and val dataloader
    for phase, dataset_opt in opt["datasets"].items():
        if phase == "train":
            train_set = create_dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt["batch_size"]))
            total_iters = int(opt["train"]["niter"])
            total_epochs = int(math.ceil(total_iters / train_size))
            print(f"total epochs: {total_epochs}")
            train_sampler = None

            train_loader = create_dataloader(train_set, dataset_opt, opt, train_sampler)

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
        elif phase in ["val", "valaug"]:
            val_set = create_dataset(dataset_opt, split=phase)
            val_loader = create_dataloader(val_set, dataset_opt, opt, None)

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
    deg_list = opt['distortion']['train']
    teacher_model = DegradationClassifierResnet(len(deg_list))
    student_model = DegradationClassifier(len(deg_list))
    teacher_model = teacher_model.to(device)
    student_model = student_model.to(device)
    logger.info(teacher_model)
    logger.info(student_model)
    teacher_model.eval()

    assert opt['path']['pretrain_teacher_model_path'] is not None
    teacher_model.load_state_dict(torch.load(opt['path']['pretrain_teacher_model_path']))

    num_params_t = sum(p.numel() for p in teacher_model.parameters())
    num_params_s = sum(p.numel() for p in student_model.parameters())
    print(f"Total parameters of teacher: {num_params_t / 1e6:.2f} M")
    print(f"Total parameters of student: {num_params_s / 1e6:.2f} M")

    #### resume training
    scale = opt['degradation']['scale']

    #### training
    T = 1.0
    weight = 0.9
    current_step = 0
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(student_model.parameters(), lr=opt['train']['lr'], betas=(opt['train']['beta1'], opt['train']['beta2']))
    

    for epoch in range(total_epochs + 2):
        for idx, train_data in tqdm(enumerate(train_loader),  total=len(train_loader), leave=False):
            current_step += 1

            if current_step > total_iters:
                break

            LQ, GT, deg_type = train_data["LQ"].to(device), train_data["GT"].to(device), train_data["type"]
            deg_type_idx = torch.tensor([deg_list.index(deg) for deg in deg_type]).to(device)
            deg_type_target = torch.nn.functional.one_hot(deg_type_idx, num_classes=len(deg_list)).float().to(device)
            with torch.no_grad():
                teacher_logits = teacher_model(LQ)

            student_logits = student_model(LQ)
            log_q = F.log_softmax(student_logits / T, dim=1)
            p = F.softmax(teacher_logits / T, dim=1)

            loss_ce = criterion(student_logits, deg_type_idx)
            loss_kl = F.kl_div(log_q, p, reduction='batchmean')
            loss = weight * loss_ce + (1 - weight) * loss_kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if current_step % opt["logger"]["print_freq"] == 0:
                message = "<epoch:{:3d}, iter:{:8,d}, loss:{:.4f}".format(
                    epoch, current_step, loss.item()
                )
                logger.info(message)

            if current_step % opt['train']['val_freq'] == 0:
                correct = 0
                total = 0
                student_model.eval()
                for idx, val_data in tqdm(enumerate(val_loader), total=len(val_loader), leave=False):
                    LQ, GT, deg_type = val_data["LQ"].to(device), val_data["GT"].to(device), val_data["type"]
                    deg_type_idx = torch.tensor([deg_list.index(deg) for deg in deg_type])

                    logits = student_model(LQ)
                    preds = torch.argmax(logits, dim=1)
                    # print(preds, deg_type_idx)
                    check = (preds.cpu() == deg_type_idx)
                    correct += check.sum().item()
                    total += deg_type_idx.size(0)

                accuracy = correct / total * 100
                student_model.train()
                
                logger_val = logging.getLogger("val")  # validation logger
                logger_val.info(
                    "<epoch:{:3d}, iter:{:8,d}, accuracy: {:.4f}".format(
                        epoch, current_step, accuracy
                    )
                )
                print("<epoch:{:3d}, iter:{:8,d}, accuracy: {:.4f}".format(
                        epoch, current_step, accuracy
                    ))
            
            if current_step % opt['logger']['save_checkpoint_freq'] == 0:
                # Save model
                logger.info("Saving models and training states.")
                save_filename = "{}_DC.pth".format(current_step)
                save_path = os.path.join(opt["path"]["models"], save_filename)
                state_dict = student_model.state_dict()
                for key, param in state_dict.items():
                    state_dict[key] = param.cpu()
                torch.save(state_dict, save_path)



    logger.info("End of Degradation Classifier training.")


if __name__ == "__main__":
    main()