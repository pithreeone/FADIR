import logging
from collections import OrderedDict
import os
import numpy as np

import math
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
import torchvision.utils as tvutils
from tqdm import tqdm
from ema_pytorch import EMA

import models.lr_scheduler as lr_scheduler
import models.networks as networks
from models.optimizer import Lion

from models.modules.loss import MatchingLoss

from .base_model import BaseModel
import time
from utils.post_processing import color_correction

logger = logging.getLogger("base")


class DenoisingModel(BaseModel):
    def __init__(self, opt, opt_ff=None):
        super(DenoisingModel, self).__init__(opt)

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.amp_dtype = dtype_map[opt["network_G"].get("amp_dtype") or "bfloat16"]

        if opt["dist"]:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1  # non dist training
        train_opt = opt["train"]

        if opt_ff is not None:
            self.opt_ff = opt_ff
            self.fs_model = networks.define_G(opt_ff).to(self.device)
        else:
            self.fs_model = None

        # define network and load pretrained models
        self.model = networks.define_G(opt).to(self.device)
        num_params = sum(p.numel() for p in self.model.parameters())
        print("Total parameters: {:.2f} M".format(num_params / 1e6))
        logger.info(self.fs_model)
        logger.info(self.model)
        
        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model, device_ids=[torch.cuda.current_device()]
            )
            if self.fs_model is not None:
                self.fs_model = DistributedDataParallel(
                    self.fs_model, device_ids=[torch.cuda.current_device()]
                )
                self.fs_model.eval()
        else:
            self.model = DataParallel(self.model)
        # print network
        # self.print_network()
        self.load_fs()
        self.load()

        if self.is_train:
            self.model.train()

            is_weighted = opt['train']['is_weighted']
            loss_type = opt['train']['loss_type']
            self.loss_fn = MatchingLoss(loss_type, is_weighted).to(self.device)
            self.weight = opt['train']['weight']
            self.use_first_stage = opt['network_G']['setting']['use_first_stage']

            # optimizers
            wd_G = train_opt["weight_decay_G"] if train_opt["weight_decay_G"] else 0
            optim_params = []
            for (
                k,
                v,
            ) in self.model.named_parameters():  # can optimize for a part of the model
                if v.requires_grad:
                    optim_params.append(v)
                else:
                    if self.rank <= 0:
                        logger.warning("Params [{:s}] will not optimize.".format(k))

            if train_opt['optimizer'] == 'Adam':
                self.optimizer = torch.optim.Adam(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt['optimizer'] == 'AdamW':
                self.optimizer = torch.optim.AdamW(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt['optimizer'] == 'Lion':
                self.optimizer = Lion(
                    optim_params, 
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            else:
                print('Not implemented optimizer, default using Adam!')

            self.optimizers.append(self.optimizer)

            # schedulers
            if train_opt["lr_scheme"] == "MultiStepLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.MultiStepLR_Restart(
                            optimizer,
                            train_opt["lr_steps"],
                            restarts=train_opt["restarts"],
                            weights=train_opt["restart_weights"],
                            gamma=train_opt["lr_gamma"],
                            clear_state=train_opt["clear_state"],
                        )
                    )
            elif train_opt["lr_scheme"] == "TrueCosineAnnealingLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        torch.optim.lr_scheduler.CosineAnnealingLR(
                            optimizer, 
                            T_max=train_opt["niter"],
                            eta_min=train_opt["eta_min"])
                    ) 
            else:
                raise NotImplementedError("MultiStepLR learning rate scheme is enough.")

            self.ema = EMA(self.model, beta=0.9995, update_every=10).to(self.device)
            self.log_dict = OrderedDict()

    def feed_data(self, state, LQ, GT=None, FS=None, text_context=None, image_context=None, deg_type=None):
        self.state = state.to(self.device)    # noisy_state
        self.condition = LQ.to(self.device)  # LQ
        if GT is not None:
            self.state_0 = GT.to(self.device)  # GT
        self.FS = None
        if FS is not None:
            self.FS = FS.to(self.device)
        self.text_context = text_context
        self.image_context = image_context
        self.deg_type = deg_type

    def optimize_parameters(self, step, timesteps, sde=None):
        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
            sde.set_mu(self.condition)

            self.optimizer.zero_grad()

            timesteps = timesteps.to(self.device)

            ### First stage prediction
            # if np.random.rand() > 0.5:
            #     with torch.no_grad():
            #         self.FS = (self.fs_model(self.condition * 2.0 - 1.0) + 1.0) / 2.0

            #     # Get noise and score
            #     noise = sde.noise_fn(self.state, timesteps.squeeze(), text_context=self.text_context, image_context=self.image_context, deg_type=self.deg_type, FS=self.FS)
            # else:
            
            ### Use FS training
            if self.use_first_stage:
                with torch.no_grad():
                    FS, dec_feats, _ = self.fs_model(self.condition * 2.0 - 1.0, return_dec_feat=True, deg_type=self.deg_type)
                    self.FS = (FS + 1.0) / 2.0
            noise = sde.noise_fn(self.state, timesteps.squeeze(), text_context=self.text_context, image_context=self.image_context, deg_type=self.deg_type, FS=self.FS)
            score = sde.get_score_from_noise(noise, timesteps)

            # Learning the maximum likelihood objective for state x_{t-1}
            xt_1_expection = sde.reverse_sde_step_mean(self.state, score, timesteps)
            xt_1_optimum = sde.reverse_optimum_step(self.state, self.state_0, timesteps)
            loss = self.weight * self.loss_fn(xt_1_expection, xt_1_optimum)

            loss.backward()
        self.optimizer.step()
        self.ema.update()

        # set log
        self.log_dict["loss"] = loss.item()

    def test(self, sde=None, mode='posterior', save_states=False, **kwargs):
        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
            sde.set_mu(self.condition)

            self.model.eval()
            with torch.no_grad():
                time_stamp0 = time.time()
                if self.FS is None:
                    with torch.no_grad():
                        self.FS = (self.fs_model(self.condition * 2.0 - 1.0, deg_type=self.deg_type) + 1.0) / 2.0
                time_stamp1 = time.time()
                if mode == 'sde':
                    self.output = sde.reverse_sde(self.state, save_states=save_states, text_context=self.text_context, image_context=self.image_context, deg_type=self.deg_type, FS=self.FS, **kwargs)
                elif mode == 'ode':
                    self.output = sde.reverse_ode(self.state, save_states=save_states, text_context=self.text_context, image_context=self.image_context, deg_type=self.deg_type, FS=self.FS, **kwargs)
                else:
                    self.output = sde.reverse_posterior(self.state, save_states=save_states, text_context=self.text_context, image_context=self.image_context, deg_type=self.deg_type, FS=self.FS, **kwargs)
                time_stamp2 = time.time()
        
        # color correction
        # self.output = color_correction(self.output, self.FS, colorfix_type='adain')

        
        self.time_measure = {
            "fs_time": time_stamp1 - time_stamp0,
            "generation_time": time_stamp2 - time_stamp1
        }
        # logger.info(f"FS time: {self.time_measure['fs_time']}, Inference time: {self.time_measure['generation_time']}")

        self.model.train()

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_GT=True):
        out_dict = OrderedDict()
        out_dict["Input"] = self.condition.detach()[0].float().cpu()
        out_dict["Output"] = self.output.detach()[0].float().cpu()
        out_dict["FS"] = self.FS
        if need_GT:
            out_dict["GT"] = self.state_0.detach()[0].float().cpu()
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.model)
        if isinstance(self.model, nn.DataParallel) or isinstance(
            self.model, DistributedDataParallel
        ):
            net_struc_str = "{} - {}".format(
                self.model.__class__.__name__, self.model.module.__class__.__name__
            )
        else:
            net_struc_str = "{}".format(self.model.__class__.__name__)
        if self.rank <= 0:
            logger.info(
                "Network G structure: {}, with parameters: {:,d}".format(
                    net_struc_str, n
                )
            )
            logger.info(s)

    def load(self):
        load_path_G = self.opt["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading model for G [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.model, self.opt["path"]["strict_load"])

    def load_fs(self):
        load_path_G = self.opt_ff["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading first-stage model [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.fs_model, self.opt_ff["path"]["strict_load"])

    def save(self, iter_label):
        self.save_network(self.model, "G", iter_label)
        self.save_network(self.ema.ema_model, "EMA", 'lastest')
