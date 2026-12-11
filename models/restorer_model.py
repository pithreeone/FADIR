import logging
from collections import OrderedDict

import torch
from torch.nn.parallel import DataParallel, DistributedDataParallel
from ema_pytorch import EMA

import models.networks as networks
from models.modules.loss import MatchingLoss

from .base_model import BaseModel

logger = logging.getLogger("base")


class RestorerModel(BaseModel):
    """Stage 1: the regression restorer."""
    def __init__(self, opt):
        super(RestorerModel, self).__init__(opt)
        train_opt = opt["train"]

        if self.rank != -1:
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")

        self.model = networks.define_G(opt).to(self.device)
        num_params = sum(p.numel() for p in self.model.parameters())
        logger.info("Total parameters: {:.2f} M".format(num_params / 1e6))
        logger.info(self.model)

        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model, device_ids=[torch.cuda.current_device()], find_unused_parameters=opt["find_unused_parameters"]
            )
        else:
            self.model = DataParallel(self.model)

        self.load()

        if self.is_train:
            self.model.train()

            self.loss_fn = MatchingLoss(train_opt['loss_type']).to(self.device)
            self.setup_optimizer(train_opt, train_opt["lr_max_niter"])

            self.ema = EMA(self.model, beta=train_opt["ema"]["beta"], update_every=train_opt["ema"]["update_every"]).to(self.device)
            self.log_dict = OrderedDict()

    def feed_data(self, input, target=None, deg_type=None):
        self.input = input.to(self.device)    # LQ
        self.target = target.to(self.device) if target is not None else None  # GT
        self.deg_type = deg_type

    def optimize_parameters(self):
        self.optimizer.zero_grad()

        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
            output = self.model(self.input * 2.0 - 1.0, deg_type=self.deg_type)
            output = (output + 1.0) / 2.0
            loss = self.loss_fn(output, self.target)

        loss.backward()
        self.optimizer.step()
        self.ema.update()

        self.log_dict["loss"] = loss.item()

    def test(self):
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
                output = self.model(self.input * 2.0 - 1.0, deg_type=self.deg_type)
                self.output = (output + 1.0) / 2.0
        self.model.train(was_training)
        return self.output

    def load(self):
        load_path_G = self.opt["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading model for G [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.model, self.opt["path"]["strict_load"])

    def get_current_visuals(self, need_GT=True):
        out_dict = OrderedDict()
        out_dict["Input"] = self.input.detach()[0].float().cpu()
        out_dict["Output"] = self.output.detach()[0].float().cpu()
        if need_GT:
            out_dict["GT"] = self.target.detach()[0].float().cpu()
        return out_dict

    def save(self, iter_label):
        self.save_network(self.model, "G", iter_label)
        self.save_network(self.ema.ema_model, "EMA", "latest")
