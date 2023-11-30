from lightGE.core.transformer.encoder import Encoder
from lightGE.core.transformer.decoder import Decoder
from lightGE.core.nn import Model
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Linear
import numpy as np


# Transformer模型
class Transformer(Model):
    def __init__(self, encoder_block=3, decoder_block=3, batch=8, sentence_len=5, n_inputs=512, n_heads=8,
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
        self.encoder = Encoder(block_num=encoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_feedforward=hidden_feedforward)
        self.decoder = Decoder(block_num=decoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_feedforward=hidden_feedforward)
        self.linear = Linear(n_inputs, vocab_len)


    def forward(self, inputs: tuple[Tensor], input_lens, output_lens) -> Tensor:
        encoders_output = self.encoder(inputs[0], input_lens)
        x = self.decoder(encoders_output, inputs[1], input_lens, output_lens)
        x: Tensor = self.linear(x)
        return x.softmax()



if __name__ == '__main__':
    batch = 5
    sentence_len = 10
    n_inputs = 20
    batchInput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    batchOutput = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    inputLen = [8, 0, 6, 1, 9]
    outputLen = [1, 2, 3, 4, 5]
    T = Transformer(encoder_block=5, decoder_block=5, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs)
    y: Tensor = T((batchInput, batchOutput), inputLen, outputLen)
    print(y.shape)
