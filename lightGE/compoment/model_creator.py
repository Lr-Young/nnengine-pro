
import streamlit as st
from lightGE.core.nn import *
from lightGE.core.mnist import MNIST
from lightGE.core.transformer.transformer import *
from lightGE.core.transformer.decoder import *
from lightGE.core.transformer.encoder import *
from lightGE.core.transformer.add_norm import *
from lightGE.core.transformer.attention import *

class ModelCreator:
    @classmethod
    def create(cls, data: list):
        if len(data) == 0:
            st.warning('没有创建任何模型！请至少创建一个模型', icon="⚠️")
            return None
        else:
            models: list[Model] = []
            for model_data in data:
                model_name = model_data['type']
                match model_name:
                    case 'Linear':
                        models.append(Linear(n_inputs=model_data['n_inputs'],
                                             n_outputs=model_data['n_outputs']))
                    case 'Conv2d':
                        models.append(Conv2d(n_inputs=model_data['n_inputs'],
                                             n_outputs=model_data['n_outputs'],
                                             filter_size=model_data['filter_size'],
                                             stride=model_data['stride'],
                                             padding=model_data['padding'],
                                             bias=model_data['bias']))
                    case 'MaxPool2d':
                        models.append(MaxPool2d(filter_size=model_data['filter_size'],
                                                stride=model_data['stride'],
                                                padding=model_data['padding']))
                    case 'AvgPool2d':
                        models.append(AvgPool2d(filter_size=model_data['filter_size'],
                                                stride=model_data['stride'],
                                                padding=model_data['padding']))
                    case 'LSTM':
                        models.append(LSTM(n_inputs=model_data['n_inputs'],
                                           n_hidden=model_data['n_hidden'],
                                           n_outputs=model_data['n_outputs'],))
                    case 'Tanh':
                        models.append(Tanh())
                    case 'Sigmoid':
                        models.append(Sigmoid())
                    case 'ReLu':
                        models.append(ReLu())
                    case 'BatchNorm1d':
                        models.append(BatchNorm1d(n_inputs=model_data['n_inputs']))
                    case 'BatchNorm2d':
                        models.append(BatchNorm2d(n_inputs=model_data['n_inputs']))
                    case 'Dropout':
                        models.append(Dropout(p=model_data['p']))
                    case 'Dropout2d':
                        models.append(Dropout2d(p=model_data['p']))
                    case 'MNIST':
                        models.append(MNIST())
                    case 'SelfAttention':
                        models.append(SelfAttention(n_inputs=model_data['n_inputs'],
                                                    n_outputs=model_data['n_outputs'],
                                                    mask=model_data['mask']))
                    case 'MultiAttention':
                        models.append(MultiAttention(n_heads=model_data['n_heads'],
                                                     n_inputs=model_data['n_inputs'],
                                                     mask=model_data['mask']))
                    case 'AddNorm':
                        models.append(AddNorm(sentence_len=model_data['sentence_len'],
                                              n_inputs=model_data['n_inputs']))
                    case 'Linear':
                        models.append(Linear(n_inputs=model_data['n_inputs'],
                                             n_outputs=model_data['n_outputs']))
                    case 'FeedForward':
                        models.append(FeedForward(n_inputs=model_data['n_inputs'],
                                                  hidden=model_data['hidden'],
                                                  ndrop_prob=model_data['ndrop_prob']))
                    case 'PositionalEmbedding':
                        models.append(PositionalEmbedding(embedding_len=model_data['embedding_len'],
                                                          sentence_len=model_data['sentence_len']))
                    case 'EncoderBlock':
                        models.append(EncoderBlock(batch=model_data['batch'],
                                                   sentence_len=model_data['sentence_len'],
                                                   n_inputs=model_data['n_inputs'],
                                                   n_heads=model_data['n_heads'],
                                                   hidden_feedforward=model_data['hidden_feedforward'],
                                                   ndrop_prob=model_data['ndrop_prob']))
                    case 'Encoder':
                        models.append(Encoder(block_num=model_data['block_num'],
                                              batch=model_data['batch'],
                                              sentence_len=model_data['sentence_len'],
                                              n_inputs=model_data['n_inputs'],
                                              n_heads=model_data['n_heads'],
                                              hidden_feedforward=model_data['hidden_feedforward'],
                                              ndrop_prob=model_data['ndrop_prob']))
                    case 'DecoderBlock':
                        models.append(DecoderBlock(batch=model_data['batch'],
                                                   sentence_len=model_data['sentence_len'],
                                                   n_inputs=model_data['n_inputs'],
                                                   n_heads=model_data['n_heads'],
                                                   hidden_feedforward=model_data['hidden_feedforward'],
                                                   ndrop_prob=model_data['ndrop_prob']))
                    case 'Decoder':
                        models.append(Decoder(block_num=model_data['block_num'],
                                              batch=model_data['batch'],
                                              sentence_len=model_data['sentence_len'],
                                              n_inputs=model_data['n_inputs'],
                                              n_heads=model_data['n_heads'],
                                              hidden_feedforward=model_data['hidden_feedforward'],
                                              ndrop_prob=model_data['ndrop_prob']))
                    case 'Transformer':
                        models.append(Transformer(encoder_block=model_data['encoder_block'],
                                                  decoder_block=model_data['decoder_block'],
                                                  batch=model_data['batch'],
                                                  sentence_len=model_data['sentence_len'],
                                                  n_inputs=model_data['n_inputs'],
                                                  n_heads=model_data['n_heads'],
                                                  hidden_feedforward=model_data['hidden_feedforward'],
                                                  vocab_len=model_data['vocab_len'],
                                                  ndrop_prob=model_data['ndrop_prob']))
            return Sequential(models)
