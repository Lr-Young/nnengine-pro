from typing import Tuple
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Model
from lightGE.core.transformer.attention import MultiAttention
from lightGE.core.transformer.add_norm import AddNorm
from lightGE.core.transformer.feed_forward import FeedForward


class DecoderBlock(Model):
    def __init__(self, batch, sentence_len, n_inputs, n_heads, hidden_feedforward):
        """
        :param batch:                   batch个数
        :param sentence_len:            句子的长度（一个句子的单词数）
        :param n_inputs:                单词嵌入式向量 Embedding的长度
        :param n_heads:                 Multi Attention中header的个数
        :param hidden_feedforward:      FeedForward 中间隐藏层的向量长度
        """
        super(DecoderBlock, self).__init__()
        self.mask_multi_attention = MultiAttention(n_heads, n_inputs, True)
        self.add_norm1 = AddNorm(batch, sentence_len, n_inputs)
        self.multi_attention = MultiAttention(n_heads, n_inputs, False)
        self.add_norm2 = AddNorm(batch, sentence_len, n_inputs)
        self.feed_forward = FeedForward(n_inputs, hidden_feedforward)
        self.add_norm3 = AddNorm(batch, sentence_len, n_inputs)

    def forward(self, inputs_from_outputs: Tensor, inputs_from_encoder: Tensor) -> Tensor:
        mask_multi_out1 = self.mask_multi_attention((inputs_from_outputs,))
        add_out1 = self.add_norm1((inputs_from_outputs, mask_multi_out1))
        multi_out2 = self.multi_attention((add_out1, inputs_from_encoder))
        add_out2 = self.add_norm2((add_out1, multi_out2))
        feed_out = self.feed_forward(add_out2)
        return self.add_norm3((add_out2, feed_out))


class Decoder(Model):
    def __init__(self, block_num, batch, sentence_len, n_inputs, n_heads, hidden_feedforward):
        super(Decoder, self).__init__()
        self.blocks = [DecoderBlock(batch, sentence_len, n_inputs, n_heads, hidden_feedforward) for _
                       in range(block_num)]

    def forward(self, inputs_from_outputs: Tensor, inputs_from_encoder: Tensor) -> Tensor:
        """
        :param inputs_from_outputs: input from Encoder out mat C
        :param inputs_from_encoder: input from Output (batch_size, sentence_len, word_vec_len)
        :return: [batch, sentence_len, n_inputs]
        """
        x = inputs_from_outputs
        for block in self.blocks:
            x = block(x, inputs_from_encoder)
        return x

