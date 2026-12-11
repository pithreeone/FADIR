import os
import random

import cv2
import numpy as np
import torch.utils.data as data

import data.util as util
from data.noise import add_gaussian_noise


class MDDataset(data.Dataset):
    """
    Multi-degradation dataset: GT/LQ pairs of several tasks under <dataroot>/<task>/{GT,LQ}.

    Training cycles through the tasks and draws a random image of each; noisy_<sigma> has
    GT only and synthesizes the noise on the fly. For hazy, several LQ images share one GT,
    matched by the name prefix before '_'. Other pairs are matched by sorted file name.
    Validation walks through the tasks in turn and crops the top-left 512x512.
    """

    def __init__(self, opt, split='train'):
        super().__init__()
        self.opt = opt
        self.phase = opt["phase"]
        self.size = opt["patch_size"]
        self.deg_types = opt["distortion"][split]
        self.distortion = {}
        for deg_type in self.deg_types:
            GT_paths, LR_paths = self._get_pairs(opt["dataroot"], deg_type)
            self.distortion[deg_type] = (GT_paths, LR_paths)
        self.data_lens = [len(self.distortion[deg_type][0]) for deg_type in self.deg_types]

    def _get_pairs(self, dataroot, deg_type):
        if self.phase != "train":
            folder = os.path.join(dataroot, deg_type)
        elif deg_type == 'rainy_L':
            folder = os.path.join(dataroot, "rainy", "RainTrainL")
        elif deg_type.startswith('noisy'):  # noise is added on the fly to the clean images
            return util.get_image_paths(os.path.join(dataroot, 'noisy_25', 'GT')), None
        else:
            folder = os.path.join(dataroot, deg_type)

        GT_paths = util.get_image_paths(os.path.join(folder, "GT"))
        LR_paths = util.get_image_paths(os.path.join(folder, "LQ"))
        if self.phase == "train" and deg_type == 'hazy':
            # e.g. LQ/0025_0.8_0.04.jpg -> GT/0025.jpg
            gt_by_name = {os.path.splitext(os.path.basename(p))[0]: p for p in GT_paths}
            GT_paths = [gt_by_name[os.path.basename(p).split("_")[0]] for p in LR_paths]
        assert len(GT_paths) == len(LR_paths), \
            f"{folder}: {len(GT_paths)} GT images but {len(LR_paths)} LQ images"
        return GT_paths, LR_paths

    def __getitem__(self, index):
        # choose degradation type and data index
        type_id = int(index % len(self.deg_types))
        if self.phase == "train":
            deg_type = self.deg_types[type_id]
            index = np.random.randint(self.data_lens[type_id])
        else:
            while index // len(self.deg_types) >= self.data_lens[type_id]:
                index += 1
                type_id = int(index % len(self.deg_types))
            deg_type = self.deg_types[type_id]
            index = index // len(self.deg_types)

        # get GT image
        GT_path = self.distortion[deg_type][0][index]
        img_GT = util.read_img(GT_path)  # return: Numpy float32, HWC, BGR, [0,1]

        # get LQ image
        if deg_type.startswith('noisy') and self.phase == 'train':
            img_LQ = add_gaussian_noise(img_GT, sigma=int(deg_type.split('_')[1]))
        else:
            img_LQ = util.read_img(self.distortion[deg_type][1][index])

        if self.phase == "train":
            H, W, C = img_GT.shape

            if H < self.size or W < self.size:
                scale = max(self.size / H, self.size / W, 1.0)
                new_H = round(H * scale)
                new_W = round(W * scale)
                img_GT = cv2.resize(img_GT, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
                img_LQ = cv2.resize(img_LQ, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
                H, W = new_H, new_W

            # random crop
            rnd_h = random.randint(0, max(0, H - self.size))
            rnd_w = random.randint(0, max(0, W - self.size))
            img_GT = img_GT[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]
            img_LQ = img_LQ[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]

            # augmentation - flip, rotate
            img_LQ, img_GT = util.augment([img_LQ, img_GT], self.opt["use_flip"], self.opt["use_rot"])
        else:
            img_GT = img_GT[:512, :512, :]
            img_LQ = img_LQ[:512, :512, :]

        return {"GT": util.to_tensor(img_GT), "LQ": util.to_tensor(img_LQ), "type": deg_type, "GT_path": GT_path}

    def __len__(self):
        return np.sum(self.data_lens)
