import os

import torch.utils.data as data

import data.util as util


class LQGTDataset(data.Dataset):
    """
    Test pairs of LQ and GT images, matched by file name. An LQ image whose name has no
    GT counterpart is matched by the prefix before the first '_' (e.g. SOTS:
    IN/0001_0.8_0.2.jpg -> GT/0001.png, where several hazy images share one GT).
    """

    def __init__(self, opt, split=None):
        super().__init__()
        self.opt = opt
        self.LR_paths = util.get_image_paths(opt["dataroot_LQ"])
        GT_paths = util.get_image_paths(opt["dataroot_GT"])

        gt_by_name = {os.path.splitext(os.path.basename(p))[0]: p for p in GT_paths}
        self.GT_paths = []
        for lr_path in self.LR_paths:
            name = os.path.splitext(os.path.basename(lr_path))[0]
            gt_path = gt_by_name.get(name, gt_by_name.get(name.split('_')[0]))
            if gt_path is None:
                raise ValueError(f"No GT image in {opt['dataroot_GT']} for {lr_path}")
            self.GT_paths.append(gt_path)

    def __getitem__(self, index):
        GT_path, LR_path = self.GT_paths[index], self.LR_paths[index]
        img_GT = util.read_img(GT_path)  # Numpy float32, HWC, BGR, [0,1]
        img_LR = util.read_img(LR_path)
        return {"LQ": util.to_tensor(img_LR), "GT": util.to_tensor(img_GT), "LQ_path": LR_path, "GT_path": GT_path}

    def __len__(self):
        return len(self.LR_paths)
