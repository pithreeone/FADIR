import os
import random
import sys

from PIL import Image
import cv2
import lmdb
import numpy as np
import torch
import torch.utils.data as data
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
from data.deg_util import add_gaussian_noise

try:
    sys.path.append("..")
    import data.util as util
except ImportError:
    pass

def clip_transform(np_image, resolution=224):
    pil_image = Image.fromarray((np_image * 255).astype(np.uint8))
    return Compose([
        Resize(resolution, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(resolution), 
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])(pil_image)

class MDDataset(data.Dataset):
    """
    Read LR (Low Quality, here is LR) and GT image pairs.
    The pair is ensured by 'sorted' function, so please check the name convention.
    """

    def __init__(self, opt, split='train'):
        super().__init__()
        self.opt = opt
        self.size = opt["patch_size"]
        self.deg_types = opt["distortion"][split]
        self.distortion = {}
        self.use_cdd11 = opt["use_cdd11"]
        for deg_type in self.deg_types:
            if (opt['name'] == 'Train_Dataset'):
                if self.use_cdd11:
                    GT_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], "clear")
                    )  # GT list
                    LR_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], deg_type)
                    )  # LR list
                else:
                    if deg_type == 'rainy' or deg_type == 'rainy_H' or deg_type == 'rainy_L':
                        # Low rain density
                        GT_paths_1 = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], "rainy/RainTrainL", "GT")
                        )
                        LR_paths_1 = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], "rainy/RainTrainL", "LQ")
                        )
                        GT_paths_2 = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], "rainy/RainTrainH", "GT")
                        )
                        LR_paths_2 = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], "rainy/RainTrainH", "LQ")
                        )
                        # GT_paths = GT_paths_1 + GT_paths_2
                        # LR_paths = LR_paths_1 + LR_paths_2
                        if deg_type == 'rainy' or deg_type == 'rainy_L':
                            GT_paths = GT_paths_1
                            LR_paths = LR_paths_1
                        elif deg_type == 'rainy_H':
                            GT_paths = GT_paths_2
                            LR_paths = LR_paths_2
                    elif deg_type == 'hazy':
                        GT_paths = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], deg_type, "GT")
                        )
                        LR_paths = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], deg_type, "LQ")
                        )
                        GT_L_new = []
                        for lr_path in LR_paths:
                            dirpath = os.path.dirname(lr_path)
                            filename = os.path.basename(lr_path)
                            base = filename.split("_")[0]         # "0025"
                            ext = os.path.splitext(filename)[1]   # ".jpg"
                            dirpath  = dirpath.replace("LQ", "GT")
                            gt_path = os.path.join(dirpath, base + ext)
                            assert gt_path in GT_paths, f"gt_path not found: {gt_path}"
                            GT_L_new.append(gt_path)                           
                        GT_paths = GT_L_new
                    elif deg_type in ['noisy_15', 'noisy_25', 'noisy_50']:
                        GT_paths = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], 'noisy_25', 'GT')
                        )  # GT list
                        LR_paths = None
                    else:
                        GT_paths = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], deg_type, 'GT')
                        )  # GT list
                        LR_paths = util.get_image_paths(
                            opt["data_type"], os.path.join(opt["dataroot"], deg_type, 'LQ')
                        )  # LR list
            elif (opt['name'] == 'Val_Dataset'):
                if self.use_cdd11:
                    GT_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], "clear")
                    )  # GT list
                    LR_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], deg_type)
                    )  # LR list
                else:
                    GT_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], deg_type, 'GT')
                    )  # GT list
                    LR_paths = util.get_image_paths(
                        opt["data_type"], os.path.join(opt["dataroot"], deg_type, 'LQ')
                    )  # LR list

            self.distortion[deg_type] = (GT_paths, LR_paths)
        self.data_lens = [len(self.distortion[deg_type][0]) for deg_type in self.deg_types]

        self.random_scale_list = [1]

        self.deg_weights = np.array([3.0, 3.0, 1.0, 1.0, 1.0])  # higher = sampled more
        self.deg_weights = self.deg_weights / self.deg_weights.sum()

    def __getitem__(self, index):

        # choose degradation type and data index

        type_id = int(index % len(self.deg_types))
        # type_id = np.random.choice(
        #     len(self.deg_types),
        #     p=self.deg_weights
        # )
        # print(type_id)
        if self.opt["phase"] == "train":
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
        img_GT = util.read_img(
            None, GT_path, None
        )  # return: Numpy float32, HWC, BGR, [0,1]

        # get LQ image
        if deg_type == 'noisy_15' and self.opt["phase"] == 'train':
            img_LQ = add_gaussian_noise(img_GT, sigma=15)
        elif deg_type == 'noisy_25' and self.opt["phase"] == 'train':
            img_LQ = add_gaussian_noise(img_GT, sigma=25)
        elif deg_type == 'noisy_50' and self.opt["phase"] == 'train':
            img_LQ = add_gaussian_noise(img_GT, sigma=50)
        else:
            LQ_path = self.distortion[deg_type][1][index]
            img_LQ = util.read_img(
                None, LQ_path, None
            )  # return: Numpy float32, HWC, BGR, [0,1]

        if self.opt["phase"] == "train":
            H, W, C = img_GT.shape

            if H < self.size or W < self.size:
                scale_h = max(self.size / H, 1.0)
                scale_w = max(self.size / W, 1.0)
                scale = max(scale_h, scale_w)
                new_H = round(H * scale)
                new_W = round(W * scale)
                img_GT = cv2.resize(img_GT, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
                img_LQ = cv2.resize(img_LQ, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
                H, W = new_H, new_W            
            
            num_crops = self.opt.get("num_crops", 1)

            if num_crops > 1:
                patches_GT = []
                patches_LQ = []
                for _ in range(num_crops):
                    rnd_h = random.randint(0, max(0, H - self.size))
                    rnd_w = random.randint(0, max(0, W - self.size))
                    crop_GT = img_GT[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]
                    crop_LQ = img_LQ[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]

                    # augmentation - flip, rotate
                    crop_LQ, crop_GT = util.augment(
                        [crop_LQ, crop_GT],
                        self.opt["use_flip"],
                        self.opt["use_rot"],
                        mode=self.opt["mode"],
                    )

                    # change color space if necessary
                    if self.opt["color"]:
                        crop_GT = util.channel_convert(crop_GT.shape[2], self.opt["color"], [crop_GT])[0]
                        crop_LQ = util.channel_convert(crop_LQ.shape[2], self.opt["color"], [crop_LQ])[0]

                    # BGR to RGB, HWC to CHW, numpy to tensor
                    if crop_GT.shape[2] == 3:
                        crop_GT = crop_GT[:, :, [2, 1, 0]]
                        crop_LQ = crop_LQ[:, :, [2, 1, 0]]

                    t_GT = torch.from_numpy(np.ascontiguousarray(np.transpose(crop_GT, (2, 0, 1)))).float()
                    t_LQ = torch.from_numpy(np.ascontiguousarray(np.transpose(crop_LQ, (2, 0, 1)))).float()

                    patches_GT.append(t_GT)
                    patches_LQ.append(t_LQ)

                img_GT = torch.stack(patches_GT)
                img_LQ = torch.stack(patches_LQ)
            else:
                rnd_h = random.randint(0, max(0, H - self.size))
                rnd_w = random.randint(0, max(0, W - self.size))
                img_GT = img_GT[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]
                img_LQ = img_LQ[rnd_h : rnd_h + self.size, rnd_w : rnd_w + self.size, :]

                # augmentation - flip, rotate
                img_LQ, img_GT = util.augment(
                    [img_LQ, img_GT],
                    self.opt["use_flip"],
                    self.opt["use_rot"],
                    mode=self.opt["mode"],
                )

                # change color space if necessary
                if self.opt["color"]:
                    img_GT = util.channel_convert(img_GT.shape[2], self.opt["color"], [img_GT])[0]
                    img_LQ = util.channel_convert(img_LQ.shape[2], self.opt["color"], [img_LQ])[0]

                # BGR to RGB, HWC to CHW, numpy to tensor
                if img_GT.shape[2] == 3:
                    img_GT = img_GT[:, :, [2, 1, 0]]
                    img_LQ = img_LQ[:, :, [2, 1, 0]]

                img_GT = torch.from_numpy(np.ascontiguousarray(np.transpose(img_GT, (2, 0, 1)))).float()
                img_LQ = torch.from_numpy(np.ascontiguousarray(np.transpose(img_LQ, (2, 0, 1)))).float()
        else:
            img_GT = img_GT[:512, :512, :]
            img_LQ = img_LQ[:512, :512, :]

            # change color space if necessary
            if self.opt["color"]:
                img_GT = util.channel_convert(img_GT.shape[2], self.opt["color"], [img_GT])[0]
                img_LQ = util.channel_convert(img_LQ.shape[2], self.opt["color"], [img_LQ])[0]

            # BGR to RGB, HWC to CHW, numpy to tensor
            if img_GT.shape[2] == 3:
                img_GT = img_GT[:, :, [2, 1, 0]]
                img_LQ = img_LQ[:, :, [2, 1, 0]]

            img_GT = torch.from_numpy(np.ascontiguousarray(np.transpose(img_GT, (2, 0, 1)))).float()
            img_LQ = torch.from_numpy(np.ascontiguousarray(np.transpose(img_LQ, (2, 0, 1)))).float()

        return {"GT": img_GT, "LQ": img_LQ, "type": deg_type, "GT_path": GT_path}

    def __len__(self):
        return np.sum(self.data_lens)

