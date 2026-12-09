import argparse
import logging
import math
import os
from tqdm import tqdm
import torch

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
    opt = option.parse(args.opt, is_train=False)

    # convert to NoneDict, which returns None for missing keys
    opt = option.dict_to_nonedict(opt)
    gpu_id = opt["gpu_ids"][0]
    device = f"cuda"

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    #### mkdir and loggers
    # config loggers. Before it, the log will not work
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

    #### create train and val dataloader
    test_loaders = []
    for phase, dataset_opt in opt["datasets"].items():
        test_set = create_dataset(dataset_opt)
        test_loader = create_dataloader(test_set, dataset_opt, opt, None)
        logger.info(
            "Number of test images in [{:s}]: {:d}".format(
                dataset_opt["name"], len(test_set)
            )
        )
        test_loaders.append(test_loader)

    #### create model
    deg_list = opt['distortion']
    if opt['model'] == 'DegradationClassifierResnet':
        model = DegradationClassifierResnet(len(deg_list))
    elif opt['model'] == 'DegradationClassifier':
        model = DegradationClassifier(len(deg_list))
    else:
        model = DegradationClassifier(len(deg_list))
    model = model.to(device)
    model.load_state_dict(torch.load(opt['path']['pretrain_model_path']))

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params / 1e6:.2f} M")

    model.eval()
    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        print("\nTesting [{:s}]...".format(test_set_name))
        logger.info("\nTesting [{:s}]...".format(test_set_name))
        correct = 0
        total = 0
        for i, test_data in tqdm(enumerate(test_loader), total=len(test_loader)):
            # if i > 5:
            #     break
            LQ, GT = test_data["LQ"].to(device), test_data["GT"].to(device)
            LQ_path = test_data["LQ_path"]
            # LQ = torch.rot90(LQ, k=3, dims=[2, 3])
            # LQ = torch.flip(LQ, dims=[2])
            deg_type = [test_set_name]
            deg_type_idx = torch.tensor([deg_list.index(deg) for deg in deg_type])
            # LQ = LQ[:, :, 100:100+256, 100:100+256]
            # with torch.no_grad():
            logits = model(LQ)
            preds = torch.argmax(logits, dim=1)
            # print(preds, deg_type_idx)
            pred_correct = (preds.cpu() == deg_type_idx)
            correct += (pred_correct).sum().item()
            total += deg_type_idx.size(0)
            if pred_correct[0] == False:
                print(preds, logits, LQ_path)
        
        accuracy = correct / total * 100
        logger.info("Accuracy: {:.3f}%".format(accuracy))
        print("Accuracy: {:.3f}%".format(accuracy))


if __name__ == "__main__":
    main()