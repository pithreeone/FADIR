from models import modules as M


def define_G(opt):
    opt_net = opt["network_G"]
    return getattr(M, opt_net["which_model_G"])(**opt_net["setting"])
