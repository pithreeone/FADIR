import torch.utils.data as data

import data.util as util


class LQDataset(data.Dataset):
    """LQ images without ground truth, e.g. your own images (mode: LQ, dataroot_LQ only)."""

    def __init__(self, opt, split=None):
        super().__init__()
        self.opt = opt
        self.LQ_paths = util.get_image_paths(opt["dataroot_LQ"])

    def __getitem__(self, index):
        LQ_path = self.LQ_paths[index]
        img_LQ = util.read_img(LQ_path)  # Numpy float32, HWC, BGR, [0,1]
        return {"LQ": util.to_tensor(img_LQ), "LQ_path": LQ_path}

    def __len__(self):
        return len(self.LQ_paths)
