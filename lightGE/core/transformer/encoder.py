from lightGE.core.tensor import Tensor
from lightGE.core.nn import Model
from lightGE.core.transformer.attention import Multi_Attention
from lightGE.core.transformer.add_norm import Add_Norm
from lightGE.core.transformer.feed_forward import FeedForward


class EncoderBlock(Model):
    def __init__(self, batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward):
        """
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_attention:        self-attention输出的向量的长度
        :param hidden_feedforward:      FeedForward 中间隐藏层的向量长度
        """
        super(EncoderBlock, self).__init__()
        self.multi_attention = Multi_Attention(n_heads, hidden_attention, n_inputs, False)
        self.add_norm1 = Add_Norm(batch, sentence_len, n_inputs)
        self.feedforward = FeedForward(n_inputs, hidden_feedforward)
        self.add_norm2 = Add_Norm(batch, sentence_len, n_inputs)

    def forward(self, input: Tensor, actual_len) -> Tensor:
        '''
        :param input:
        :param mask:
        :return:                          batch * sentence_len * n_inputs
        '''
        multi_out = self.multi_attention((input,),actual_len=actual_len)
        add1_out = self.add_norm1((input, multi_out))
        feed_out = self.feedforward(add1_out)
        return self.add_norm2((add1_out, feed_out))


class Encoder(Model):
    def __init__(self, block, batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward):
        super(Encoder, self).__init__()
        self.blocks = [EncoderBlock(batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward) for _
                       in range(block)]

    def forward(self, input: Tensor, actual_len) -> Tensor:
        x = input
        for block in self.blocks:
            x = block(x,actual_len=actual_len)
        return x
