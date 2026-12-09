import logging

logger = logging.getLogger("base")


def create_model(opt, **kwargs):
    model = opt["model"]

    if model == "fadir":
        from .fadir_model import FADIRModel as M
    elif model == "restorer":
        from .restorer_model import RestorerModel as M
    else:
        raise NotImplementedError("Model [{:s}] not recognized.".format(model))
    m = M(opt, **kwargs)
    logger.info("Model [{:s}] is created.".format(m.__class__.__name__))
    return m
