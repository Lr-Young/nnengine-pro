from lightGE.core.transformer.embedding import PositionalEmbedding
from lightGE.core.transformer.encoder import Encoder
from lightGE.core.transformer.decoder import Decoder
from lightGE.core.nn import Model
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Linear
import numpy as np


# Transformer模型
class Transformer(Model):
    def __init__(self, encoder_block=6, decoder_block=6, batch=8, sentence_len=5, n_inputs=512, n_heads=2,
                 hidden_feedforward=2048, vocab_len=1000):
        """
        :param encoder_block:           Encoder模块中Encoder Block的个数
        :param decoder_block:           Decoder模块中Decoder Block的个数
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_feedforward:      FeedForward 中间隐藏层的向量长度
        :param vocab_len:                word_vec的单词个数
        """
        super(Transformer, self).__init__()
        self.positionalEmbedding = PositionalEmbedding(n_inputs, sentence_len)
        self.encoder = Encoder(block_num=encoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_feedforward=hidden_feedforward)
        self.decoder = Decoder(block_num=decoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_feedforward=hidden_feedforward)
        self.linear = Linear(n_inputs, vocab_len)

    def forward(self, *inputs, **kwargs) -> Tensor:
        src_batch = inputs[0][0]
        tgt_batch = inputs[0][1]
        src_batch_len = kwargs["lens"][0]
        tgt_batch_len = kwargs["lens"][1]
        src_batch = src_batch + self.positionalEmbedding.forward(None)
        tgt_batch = tgt_batch + self.positionalEmbedding.forward(None)
        encoders_output = self.encoder(src_batch, src_batch_len)
        x = self.decoder(encoders_output, tgt_batch, src_batch_len, tgt_batch_len)
        x: Tensor = self.linear(x)
        return x.softmax()


if __name__ == '__main__':
    batch = 10
    sentence_len = 10
    n_inputs = 20
    batchInput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    batchOutput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    inputLen = [8, 0, 6, 1, 9]
    outputLen = [1, 2, 3, 4, 5]
    T = Transformer(encoder_block=5, decoder_block=5, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs)
    y: Tensor = T((batchInput, batchOutput), lens=(inputLen, outputLen))
    print(y.shape)
