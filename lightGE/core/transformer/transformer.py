from lightGE.core.transformer.encoder import Encoder
from lightGE.core.transformer.decoder import Decoder
from lightGE.core.nn import Model
from lightGE.core.tensor import Tensor
from lightGE.core.nn import Linear
import numpy as np


class Transformer(Model):
    def __init__(self, encoder_block=3, decoder_block=3, batch=8, sentence_len=5, n_inputs=10, n_heads=3,
                 hidden_attention=10, hidden_feedforward=10, word_vec=512):
        super(Transformer, self).__init__()
        self.encoder = Encoder(block=encoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_attention=hidden_attention,
                               hidden_feedforward=hidden_feedforward)
        self.decoder = Decoder(block=decoder_block, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs,
                               n_heads=n_heads, hidden_attention=hidden_attention,
                               hidden_feedforward=hidden_feedforward)
        self.linear = Linear(n_inputs, word_vec)

    def forward(self, input: Tensor) -> Tensor:
        C = self.encoder(input)
        x = self.decoder(C)
        x: Tensor = self.linear(x)
        return x.softmax()


if __name__ == '__main__':
    batch = 5
    sentence_len = 10
    n_inputs = 20
    batchD = Tensor(np.array(np.random.randn(batch, sentence_len, n_inputs)))
    T = Transformer(encoder_block=5, decoder_block=5, batch=batch, sentence_len=sentence_len, n_inputs=n_inputs)
    y: Tensor = T(batchD)
    print(y.shape)


