import math

from lightGE.core.nn import Model
from lightGE.core.nn import Linear
from lightGE.core.tensor import Tensor, contact
import numpy as np


class Self_Attention(Model):
    def __init__(self, n_inputs, n_outputs, mask=False):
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

    def forward(self, input: Tensor):
        Q: Tensor = input.mm(self.Wq)
        K: Tensor = input.mm(self.Wk)
        V: Tensor = input.mm(self.Wv)
        attention: Tensor = Q.mm(K.transpose()) / Tensor(np.array([math.sqrt(self.n_outputs)]))
        if self.mask:
            attention = attention + maskMat(attention.shape)
        soft_attention: Tensor = attention.softmax()
        return soft_attention.mm(V)


class Multi_Attention(Model):
    def __init__(self, n_heads, n_self_outputs, n_inputs, mask=False):
        super(Multi_Attention, self).__init__()
        self.n_heads = n_heads
        self.n_self_outputs = n_self_outputs
        self.n_inputs = n_inputs
        self.n_outputs = n_inputs
        self.self_attention = []
        self.mask = mask
        for i in range(n_heads):
            self.self_attention.append(Self_Attention(self.n_inputs, self.n_self_outputs, self.mask))
        self.linear = Linear(self.n_heads * self.n_self_outputs, self.n_outputs)

    def forward(self, input: Tensor):
        con = contact([self.self_attention[i](input) for i in range(self.n_heads)], axis=-1)
        return self.linear(con)


def maskMat(shape) -> Tensor:
    return Tensor(np.array([[-1e9 if j > i else 1 for j in range(shape[-1])] for i in range(shape[-2])]),
                  autograd=False)


s = Multi_Attention(3, 5, 4, mask=True)
X = Tensor(np.array(np.random.randn(5, 4)))
y = s(X)
print(y.shape)
