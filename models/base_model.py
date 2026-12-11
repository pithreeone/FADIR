import logging
import os
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

logger = logging.getLogger("base")

AMP_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class BaseModel:
    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device("cuda" if opt["gpu_ids"] is not None else "cpu")
        self.is_train = opt["is_train"]
        self.schedulers = []
        self.optimizers = []
        self.amp_dtype = AMP_DTYPES[opt["network_G"].get("amp_dtype") or "bfloat16"]
        self.rank = torch.distributed.get_rank() if opt["dist"] else -1

    def setup_optimizer(self, train_opt, total_iters):
        """Adam / AdamW over all trainable parameters, with cosine annealing over `total_iters`."""
        optim_params = [v for v in self.model.parameters() if v.requires_grad]
        optimizers = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
        if train_opt["optimizer"] not in optimizers:
            raise NotImplementedError("Optimizer [{}] is not supported.".format(train_opt["optimizer"]))
        self.optimizer = optimizers[train_opt["optimizer"]](
            optim_params,
            lr=train_opt["lr_G"],
            weight_decay=train_opt["weight_decay_G"] or 0,
            betas=(train_opt["beta1"], train_opt["beta2"]),
        )
        self.optimizers.append(self.optimizer)

        if train_opt["lr_scheme"] != "TrueCosineAnnealingLR":
            raise NotImplementedError("LR scheme [{}] is not supported.".format(train_opt["lr_scheme"]))
        for optimizer in self.optimizers:
            self.schedulers.append(
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters, eta_min=train_opt["eta_min"])
            )

    def _set_lr(self, lr_groups_l):
        """set learning rate for warmup,
        lr_groups_l: list for lr_groups. each for a optimizer"""
        for optimizer, lr_groups in zip(self.optimizers, lr_groups_l):
            for param_group, lr in zip(optimizer.param_groups, lr_groups):
                param_group["lr"] = lr

    def _get_init_lr(self):
        # get the initial lr, which is set by the scheduler
        init_lr_groups_l = []
        for optimizer in self.optimizers:
            init_lr_groups_l.append([v["initial_lr"] for v in optimizer.param_groups])
        return init_lr_groups_l

    def update_learning_rate(self, cur_iter, warmup_iter=-1):
        for scheduler in self.schedulers:
            scheduler.step()
        #### set up warm up learning rate
        if cur_iter < warmup_iter:
            # get initial lr for each group
            init_lr_g_l = self._get_init_lr()
            # modify warming-up learning rates
            warm_up_lr_l = []
            for init_lr_g in init_lr_g_l:
                warm_up_lr_l.append([v / warmup_iter * cur_iter for v in init_lr_g])
            # set learning rate
            self._set_lr(warm_up_lr_l)

    def get_current_learning_rate(self):
        return self.optimizers[0].param_groups[0]["lr"]

    def get_current_log(self):
        return self.log_dict

    def save_network(self, network, network_label, iter_label):
        save_filename = "{}_{}.pth".format(iter_label, network_label)
        save_path = os.path.join(self.opt["path"]["models"], save_filename)
        if isinstance(network, nn.DataParallel) or isinstance(
            network, DistributedDataParallel
        ):
            network = network.module
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, save_path)

    def load_network(self, load_path, network, strict=True):
        if isinstance(network, nn.DataParallel) or isinstance(
            network, DistributedDataParallel
        ):
            network = network.module
        load_net = torch.load(load_path, map_location="cpu")
        load_net_clean = OrderedDict()  # remove unnecessary 'module.'
        for k, v in load_net.items():
            if k.startswith("module."):
                load_net_clean[k[7:]] = v
            else:
                load_net_clean[k] = v

        incompatible = network.load_state_dict(load_net_clean, strict=strict)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            logger.warning("Missing keys: {}; unexpected keys: {}".format(
                incompatible.missing_keys, incompatible.unexpected_keys))
