import math
from typing import Tuple
from lightGE.core.nn import Model
from lightGE.core.nn import Linear
from lightGE.core.tensor import Tensor, contact
import numpy as np

# Todo mask 空字符
class Self_Attention(Model):
    def __init__(self, n_inputs, n_outputs, mask=False):
        """
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_outputs:               self-attention输出的向量的长度
        :param mask:                    是否要进行mask操作（Encoder不需要 Decoder需要）
        """
        super(Self_Attention, self).__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.mask = mask
        Wq = np.random.randn(n_inputs, n_outputs)
        Wk = np.random.randn(n_inputs, n_outputs)
        Wv = np.random.randn(n_inputs, n_outputs)
        self.Wq = Tensor(Wq, autograd=True)
        self.Wk = Tensor(Wk, autograd=True)
        self.Wv = Tensor(Wv, autograd=True)

    def forward(self, inputs: Tuple[Tensor], actual_len = -1):
        '''
        :param inputs:
        :param actual_len:          输入语句的实际长度，即embedding中有效的长度，超出actual_len的部分将被mask
        :return:
        '''
        Q: Tensor = inputs[0].mm(self.Wq)
        if len(inputs) == 1:
            K: Tensor = inputs[0].mm(self.Wk)
            V: Tensor = inputs[0].mm(self.Wv)
        else:
            K: Tensor = inputs[1].mm(self.Wk)
            V: Tensor = inputs[1].mm(self.Wv)

        attention: Tensor = Q.bmm(K.transpose((0, 2, 1))) / Tensor(np.array([math.sqrt(self.n_outputs)]))
        # mask空字符
        if actual_len != -1:
            attention = attention + maskByLen(attention.shape, actual_len)
        # mask后续词
        if self.mask:
            attention = attention + maskMat(attention.shape)
        soft_attention: Tensor = attention.softmax()
        return soft_attention.bmm(V)


class Multi_Attention(Model):
    def __init__(self, n_heads, hidden_attention, n_inputs, mask=False):
        """
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_attention:        self-attention输出的向量的长度
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param mask:                    是否要进行mask操作（Encoder不需要 Decoder需要）
        """
        super(Multi_Attention, self).__init__()
        self.n_heads = n_heads
        self.hidden_attention = hidden_attention
        self.n_inputs = n_inputs
        self.n_outputs = n_inputs
        self.self_attention = []
        self.mask = mask
        for i in range(n_heads):
            self.self_attention.append(Self_Attention(self.n_inputs, self.hidden_attention, self.mask))
        self.linear = Linear(self.n_heads * self.hidden_attention, self.n_outputs)

    def forward(self, inputs: Tuple[Tensor], actual_len=-1):
        con = contact([self.self_attention[i](inputs, actual_len) for i in range(self.n_heads)], axis=-1)
        return self.linear(con)


def maskMat(shape) -> Tensor:
    return Tensor(np.array([[-1e9 if j > i else 0 for j in range(shape[-1])] for i in range(shape[-2])]),
                  autograd=False)

def maskByLen(shape, actual_len):

    return  Tensor(np.array([[-1e9 if i>=actual_len or j>=actual_len else 0 for j in range(shape[-1])]
                             for i in range(shape[-2])]),  autograd= False)

# s = Self_Attention(4, 5)
#
# ## s = Multi_Attention(3, 5, 4, mask=True)
# X = Tensor(np.array(np.random.randn(5, 4)))
# y = s((X,))
# print(y.shape)
