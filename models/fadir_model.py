import logging
from collections import OrderedDict

import torch
from torch.nn.parallel import DataParallel, DistributedDataParallel
from ema_pytorch import EMA

import models.networks as networks
from models.modules.loss import MatchingLoss

from .base_model import BaseModel

logger = logging.getLogger("base")


class FADIRModel(BaseModel):
    """Stage 2: the fidelity-aware diffusion model, conditioned on a frozen Stage-1 restorer."""
    def __init__(self, opt, opt_restorer):
        super(FADIRModel, self).__init__(opt)
        train_opt = opt["train"]

        self.opt_restorer = opt_restorer
        self.restorer = networks.define_G(opt_restorer).to(self.device)

        # define network and load pretrained models
        self.model = networks.define_G(opt).to(self.device)
        num_params = sum(p.numel() for p in self.model.parameters())
        logger.info("Total parameters: {:.2f} M".format(num_params / 1e6))
        logger.info(self.model)

        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model, device_ids=[torch.cuda.current_device()]
            )
        else:
            self.model = DataParallel(self.model)
        self.load_restorer()
        self.load()

        # the regression restorer is frozen
        self.restorer.eval()
        self.restorer.requires_grad_(False)

        if self.is_train:
            self.model.train()

            self.loss_fn = MatchingLoss(train_opt['loss_type']).to(self.device)
            self.weight = train_opt['weight']
            self.setup_optimizer(train_opt, train_opt["niter"])

            self.ema = EMA(self.model, beta=train_opt["ema"]["beta"], update_every=train_opt["ema"]["update_every"]).to(self.device)
            self.log_dict = OrderedDict()

    def feed_data(self, state, LQ, GT=None, deg_type=None):
        self.state = state.to(self.device)    # noisy_state
        self.condition = LQ.to(self.device)  # LQ
        if GT is not None:
            self.state_0 = GT.to(self.device)  # GT
        self.reg_pred = None
        self.deg_type = deg_type

    def predict_restorer(self):
        """Regression prediction x̂_R of the frozen Stage-1 restorer, in [0, 1]."""
        with torch.no_grad():
            self.reg_pred = (self.restorer(self.condition * 2.0 - 1.0, deg_type=self.deg_type) + 1.0) / 2.0

    def optimize_parameters(self, timesteps, sde):
        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
            sde.set_mu(self.condition)

            self.optimizer.zero_grad()

            timesteps = timesteps.to(self.device)

            ### Condition on the frozen regression restorer's prediction
            self.predict_restorer()
            noise = sde.noise_fn(self.state, timesteps.view(-1), deg_type=self.deg_type, reg_pred=self.reg_pred)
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

    def test(self, sde):
        was_training = self.model.training
        self.model.eval()
        with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
            sde.set_mu(self.condition)
            with torch.no_grad():
                self.predict_restorer()
                self.output = sde.reverse_posterior(self.state, deg_type=self.deg_type, reg_pred=self.reg_pred)
        self.model.train(was_training)

    def get_current_visuals(self, need_GT=True):
        out_dict = OrderedDict()
        out_dict["Input"] = self.condition.detach()[0].float().cpu()
        out_dict["Output"] = self.output.detach()[0].float().cpu()
        out_dict["reg_pred"] = self.reg_pred.detach()[0].float().cpu()
        if need_GT:
            out_dict["GT"] = self.state_0.detach()[0].float().cpu()
        return out_dict

    def load(self):
        load_path_G = self.opt["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading model for G [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.model, self.opt["path"]["strict_load"])

    def load_restorer(self):
        load_path_G = self.opt_restorer["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading regression restorer [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.restorer, self.opt_restorer["path"]["strict_load"])

    def save(self, iter_label):
        self.save_network(self.model, "G", iter_label)
        self.save_network(self.ema.ema_model, "EMA", "latest")
