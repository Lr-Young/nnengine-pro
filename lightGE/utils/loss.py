from lightGE.core.tensor import Tensor

import numpy as np


def mseLoss(pred: Tensor, target: Tensor) -> Tensor:
    return ((pred - target) * (pred - target)).sum(0)


def maeLoss(pred: Tensor, target: Tensor) -> Tensor:
    return (pred - target).abs().sum(0)


def crossEntropyLoss(pred: Tensor, target: Tensor) -> Tensor:
    return -target * pred.log() - (Tensor(np.ones_like(pred.data)) - target) * (
                Tensor(np.ones_like(pred.data)) - pred.log())


def huberLoss(pred: Tensor, target: Tensor) -> Tensor:
    diff = pred - target
    if diff.abs().data < 1:
        return (diff * diff).sum(0)
    else:
        return diff.abs().sum(0)


def nll_loss(pred: Tensor, target: Tensor) -> Tensor:
    return (-pred * target).sum(1).mean(0)


def multi_classification_cross_entropy_loss(pred: Tensor, target: Tensor) -> Tensor:
    """

    :param pred:       (..., n, d) at least 2 dimensions
    :param target:     (..., n, d) at least 2 dimensions
    :return:           (1) 1 dimensions
    """
    return (-target * pred.log()).mean(-2).sum(None)
