import torch.nn as nn
import torch.nn.functional as F


class MatchingLoss(nn.Module):
    def __init__(self, loss_type='l1'):
        super().__init__()
        if loss_type == 'l1':
            self.loss_fn = F.l1_loss
        elif loss_type == 'l2':
            self.loss_fn = F.mse_loss
        else:
            raise ValueError(f'invalid loss type {loss_type}')

    def forward(self, predict, target):
        return self.loss_fn(predict, target)
