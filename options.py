import os
import os.path as osp

import yaml

from utils import OrderedYaml, get_timestamp

Loader, Dumper = OrderedYaml()

def simple_parse(opt_path):
    with open(opt_path, mode="r", encoding="utf-8") as f:
        opt = yaml.load(f, Loader=Loader)
    return opt

def parse(opt_path, is_train=True):
    with open(opt_path, mode="r", encoding="utf-8") as f:
        opt = yaml.load(f, Loader=Loader)
    # export CUDA_VISIBLE_DEVICES
    if "RANK" not in os.environ and "WORLD_SIZE" not in os.environ:
        gpu_list = ",".join(str(x) for x in opt["gpu_ids"])
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list
        print("export CUDA_VISIBLE_DEVICES=" + gpu_list)
    else:
        print("Distributed mode detected. Keeping system CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", ""))

    opt["is_train"] = is_train

    # datasets
    if not isinstance(opt["datasets"], list):
        for phase, dataset in opt["datasets"].items():
            dataset["phase"] = phase.split("_")[0]
            dataset["distortion"] = opt["distortion"]
            for key in ("dataroot", "dataroot_GT", "dataroot_LQ"):
                if dataset.get(key) is not None:
                    dataset[key] = osp.expanduser(dataset[key])

    # path
    for key, path in opt["path"].items():
        if path and key != "strict_load":
            opt["path"][key] = osp.expanduser(path)
    if is_train:
        opt["path"]["timestamp"] = get_timestamp()
        experiments_root = osp.join(
            opt["path"]["root"], "experiments", f"{opt['name']}_{opt['path']['timestamp']}"
        )
        opt["path"]["experiments_root"] = experiments_root
        opt["path"]["models"] = osp.join(experiments_root, "models")
        opt["path"]["log"] = experiments_root
        opt["path"]["val_images"] = osp.join(experiments_root, "val_images")
    else:  # test
        results_root = osp.join(opt["path"]["root"], "results", f"{opt['name']}_{get_timestamp()}")
        opt["path"]["results_root"] = results_root
        opt["path"]["log"] = results_root

    return opt


def dict2str(opt, indent_l=1):
    """dict to string for logger"""
    msg = ""
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += " " * (indent_l * 2) + k + ":[\n"
            msg += dict2str(v, indent_l + 1)
            msg += " " * (indent_l * 2) + "]\n"
        else:
            msg += " " * (indent_l * 2) + k + ": " + str(v) + "\n"
    return msg


class NoneDict(dict):
    def __missing__(self, key):
        return None


# convert to NoneDict, which return None for missing key.
def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt
