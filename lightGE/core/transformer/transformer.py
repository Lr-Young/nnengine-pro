from lightGE.core.transformer.encoder import Encoder
from lightGE.core.transformer.decoder import Decoder
from lightGE.core.nn import Model
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Linear
import numpy as np


# Transformer模型
class Transformer(Model):
    def __init__(self, encoder_block=3, decoder_block=3, batch=8, sentence_len=5, n_inputs=10, n_heads=3,
                 hidden_attention=10, hidden_feedforward=10, word_vec=512):
        """
        :param encoder_block:           Encoder模块中Encoder Block的个数
        :param decoder_block:           Decoder模块中Decoder Block的个数
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_attention:        self-attention输出的向量的长度 ?
        :param hidden_feedforward:      FeedForward 中间隐藏层的向量长度
        :param word_vec:                word_vec的单词个数
        """
        super(Transformer, self).__init__()
        self.encoder = Encoder(block=encoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_attention=hidden_attention,
                               hidden_feedforward=hidden_feedforward)
        self.decoder = Decoder(block=decoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_attention=hidden_attention,
                               hidden_feedforward=hidden_feedforward)
        self.linear = Linear(n_inputs, word_vec)


    def forward(self, input: Tensor, output: Tensor, inputLens, outputLens) -> Tensor:
        C = self.encoder(input, inputLens)
        x = self.decoder(C, output, inputLens, outputLens)
        # x: Tensor = self.linear(x)
        # x = x.softmax()
        return x



if __name__ == '__main__':
    batch = 5
    sentence_len = 10
    n_inputs = 20
    batchInput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    batchOutput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    inputLen = [8, 0, 6, 1, 9]
    outputLen = [1, 2, 3, 4, 5]
    T = Transformer(encoder_block=5, decoder_block=5, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs)
    y: Tensor = T(batchInput, batchOutput, inputLen, outputLen)
    print(y.shape)
