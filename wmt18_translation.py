import pickle

from lightGE.data.sentenceloader import SentenceLoader
from lightGE.core.transformer.transformer import Transformer
from lightGE.utils.optimizer import Adam, SGD
from lightGE.utils.trainer import Trainer
from lightGE.utils.loss import multi_classification_cross_entropy_loss

if __name__ == "__main__":
    word_vector_size = 128
    n_heads = 4
    batch = 100

    train_sentence_loader = SentenceLoader(batch_size=batch, word_vector_size=word_vector_size)
    train_sentence_loader.load_sentences('res/simple_translation/simple_translation_en.txt',
                                         'res/simple_translation/simple_translation_zh.txt')

    eval_sentence_loader = SentenceLoader(batch_size=batch, word_vector_size=word_vector_size)
    eval_sentence_loader.load_sentences('res/simple_translation/val_simple_translation_en.txt',
                                        'res/simple_translation/val_simple_translation_zh.txt',
                                        train_loader=train_sentence_loader)

    model = Transformer(batch=batch, sentence_len=train_sentence_loader.max_sentence_len, n_inputs=word_vector_size,
                        n_heads=n_heads, vocab_len=len(train_sentence_loader.tgt_word2vec.wv.key_to_index),
                        hidden_feedforward=256)
    optimizer = Adam(parameters=model.parameters(), beta=(0.9, 0.98), d_model=word_vector_size, warmup_step=400)
    model_save_path = "tmp/translation_simple.pkl"
    trainer = Trainer(model=model, optimizer=optimizer, loss_fun=multi_classification_cross_entropy_loss,
                      transformer=True,
                      config={
                          'batch_size': batch,
                          'epochs': 1000,
                          'shuffle': False,
                          'save_path': model_save_path
                      })
    trainer.train(train_sentence_loader, eval_sentence_loader)
    trainer.save_img()
