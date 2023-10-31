import numpy as np
from lightGE.core.nn import Model
from lightGE.core.tensor import Tensor


class PositionalEmbedding(Model):
    def __init__(self, embedding_len, sentence_len):
        super(PositionalEmbedding, self).__init__()
        self.encoding = np.zeros(sentence_len, embedding_len)
        pos = np.arange(0, sentence_len)
        _2i = np.arange(0, embedding_len, step=2)
        self.encoding[:, 0::2] = np.sin(pos / (10000 ** (_2i / embedding_len)))
        self.encoding[:, 1::2] = np.cos(pos / (10000 ** (_2i / embedding_len)))

    def forward(self, input: Tensor):
        return self.encoding

