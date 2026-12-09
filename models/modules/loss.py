import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
import sys


class MatchingLoss(nn.Module):
    def __init__(self, loss_type='l1', is_weighted=False, beta=1.0):
        super().__init__()
        self.is_weighted = is_weighted
        self.loss_type = loss_type
        self.beta = beta

        if loss_type == 'l1':
            self.loss_fn = F.l1_loss
        elif loss_type == 'l2':
            self.loss_fn = F.mse_loss
        elif loss_type == 'smooth_l1':
            self.loss_fn = F.smooth_l1_loss
        else:
            raise ValueError(f'invalid loss type {loss_type}')

    def forward(self, predict, target, weights=None):

        if self.loss_type == 'smooth_l1':
            loss = self.loss_fn(predict, target, beta=self.beta, reduction='none')
        else:
            loss = self.loss_fn(predict, target, reduction='none')
        loss = einops.reduce(loss, 'b ... -> b (...)', 'mean')

        if self.is_weighted and weights is not None:
            loss = weights * loss

        return loss.mean()


