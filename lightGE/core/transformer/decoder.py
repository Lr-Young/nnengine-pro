from typing import Tuple
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Model
from lightGE.core.transformer.attention import Multi_Attention
from lightGE.core.transformer.add_norm import Add_Norm
from lightGE.core.transformer.feed_forward import FeedForward


class DecoderBlock(Model):
    def __init__(self, batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward):
        """
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_attention:        self-attention输出的向量的长度
        :param hidden_feedforward:      FeedForward 中间隐藏层的向量长度
        """
        super(DecoderBlock, self).__init__()
        self.mask_multi_attention = Multi_Attention(n_heads, hidden_attention, n_inputs, True)
        self.add_norm1 = Add_Norm(batch, sentence_len, n_inputs)
        self.multi_attention = Multi_Attention(n_heads, hidden_attention, n_inputs, False)
        self.add_norm2 = Add_Norm(batch, sentence_len, n_inputs)
        self.feed_forward = FeedForward(n_inputs, hidden_feedforward)
        self.add_norm3 = Add_Norm(batch, sentence_len, n_inputs)

    def forward(self, inputs: Tuple[Tensor],  encode_len=-1, output_len=-1) -> Tensor:
        '''
        :param inputs:                  （x,encoder）
        :param encode_len:              encoder结果的实际长度
        :param output_len:              output的实际长度
        :return:
        '''
        mask_multi_out1 = self.multi_attention((inputs[0],),actual_len = output_len)
        add_out1 = self.add_norm1((inputs[0], mask_multi_out1))
        multi_out2 = self.multi_attention((add_out1, inputs[1]),actual_len = encode_len)
        add_out2 = self.add_norm2((add_out1, multi_out2))
        feed_out = self.feed_forward(add_out2)
        return self.add_norm3((add_out2, feed_out))


class Decoder(Model):
    def __init__(self, block, batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward):
        super(Decoder, self).__init__()
        self.blocks = [DecoderBlock(batch, sentence_len, n_inputs, n_heads, hidden_attention, hidden_feedforward) for _
                       in range(block)]

    def forward(self, encoder: Tensor, output: Tensor, encode_len = -1, output_len = -1) -> Tensor:
        """
        :param encoder: encoder is Encoder out mat C
        :param output:  output is the label sentence
        :return: [batch, sentence_len, n_inputs]
        """
        x = output
        for block in self.blocks:
            x = block((x, encoder, encode_len, output_len))


