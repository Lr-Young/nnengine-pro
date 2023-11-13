from typing import Tuple
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Model
import numpy as np


class Add_Norm(Model):
    def __init__(self, batch, sentence_len, n_inputs):
        """
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        """
        super(Add_Norm, self).__init__()
        self.n_inputs = n_inputs
        self.batch = batch
        self.sentence_len = sentence_len
        self.n_inputs = n_inputs
        self.gamma = Tensor(np.array(np.random.randn(self.batch, self.sentence_len, self.n_inputs)), autograd=True)
        self.beta = Tensor(np.array(np.random.randn(self.batch, self.sentence_len, self.n_inputs)), autograd=True)
        self.eps = 1e-12

    def forward(self, inputs: Tuple[Tensor]):
        input = inputs[0] + inputs[1]
        return self.gamma * (input - input.mean(-1, keepdims=True)) / (
            (input.var(-1, keepdims=True)).sqrt()) + self.beta
