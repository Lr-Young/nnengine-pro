import math
from typing import Tuple
from lightGE.core.nn import Model
from lightGE.core.nn import Linear
from lightGE.core.tensor import Tensor, concat
import numpy as np


class SelfAttention(Model):
    def __init__(self, n_inputs, n_outputs, mask=False):
        """
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_outputs:               self-attention输出的向量的长度
        :param mask:                    是否要进行mask操作（Encoder不需要 Decoder需要）
        """
        super(SelfAttention, self).__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.mask = mask
        wq = np.random.randn(n_inputs, n_outputs)
        wk = np.random.randn(n_inputs, n_outputs)
        wv = np.random.randn(n_inputs, n_outputs)
        self.Wq = Tensor(wq, autograd=True)
        self.Wk = Tensor(wk, autograd=True)
        self.Wv = Tensor(wv, autograd=True)

    def forward(self, inputs: Tuple[Tensor], masks: Tuple[list]):
        q: Tensor = inputs[0].mm(self.Wq)
        if len(inputs) == 1:
            k: Tensor = inputs[0].mm(self.Wk)
            v: Tensor = inputs[0].mm(self.Wv)
        else:
            k: Tensor = inputs[1].mm(self.Wk)
            v: Tensor = inputs[1].mm(self.Wv)

        attention: Tensor = q.bmm(k.transpose((0, 2, 1))) / Tensor(np.array([math.sqrt(self.n_outputs)]))
        if self.mask:
            attention = attention + maskMat(attention.shape)
        attention = lenMask(attention.shape, masks) + attention
        soft_attention: Tensor = attention.softmax()
        return soft_attention.bmm(v)


class MultiAttention(Model):
    def __init__(self, n_heads, n_inputs, mask=False):
        """
        :param n_heads:                 Multi Attention中header的个数
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param mask:                    是否要进行mask操作（Encoder不需要 Decoder需要）
        """
        super(MultiAttention, self).__init__()
        self.n_heads = n_heads
        self.n_inputs = n_inputs
        self.n_outputs = n_inputs
        self.self_attention = []
        self.mask = mask
        for i in range(n_heads):
            self.self_attention.append(SelfAttention(self.n_inputs, int(self.n_inputs / self.n_heads), self.mask))
        self.linear = Linear(self.n_inputs, self.n_outputs)

    def forward(self, inputs: Tuple[Tensor], masks: Tuple[list]):
        con = concat([self.self_attention[i](inputs, masks) for i in range(self.n_heads)], axis=-1)
        return self.linear(con)


def maskMat(shape) -> Tensor:
    return Tensor(np.array([[-1e9 if j > i else 0 for j in range(shape[-1])] for i in range(shape[-2])]),
                  autograd=False)


def lenMask(shape, masks: Tuple[list]):
    mask_i = masks[0]
    if len(masks) == 1:
        mask_j = mask_i
    else:
        mask_j = masks[1]

    return Tensor(np.array([[[-1e9 if j >= mask_j[b_index] or i >= mask_i[b_index] else 0 for j in range(shape[2])] for i in range(shape[1])] for b_index in range(shape[0])]))

# s = Self_Attention(4, 5)
#
# ## s = Multi_Attention(3, 5, 4, mask=True)
# X = Tensor(np.array(np.random.randn(5, 4)))
# y = s((X,))
# print(y.shape)


