import copy
import pickle

from lightGE.data.sentenceloader import SentenceLoader
from lightGE.core.transformer.transformer import Transformer
from lightGE.utils.optimizer import Adam, SGD
from lightGE.utils.trainer import Trainer
from lightGE.utils.loss import multi_classification_cross_entropy_loss

if __name__ == "__main__":
    word_vector_size_list = [4, 8, 12, 16, 20, 24]
    n_heads_list = [1, 2, 4]
    epochs_list = [1000, 5000, 10000]
    batch = 100

    for word_vector_size in word_vector_size_list:
        for n_heads in n_heads_list:
            for epochs in epochs_list:
                sentence_loader = SentenceLoader(word_vector_size=word_vector_size)
                # sentence_loader.load_sentences(
                # ['res/simple_translation/simple_translation_en.txt', 'res/simple_translation/val_simple_translation_en.txt'],
                # ['res/simple_translation/simple_translation_zh.txt', 'res/simple_translation/val_simple_translation_zh.txt'])
                sentence_loader.load_sentences(["res/toy_translation/en.txt", "res/toy_translation/en.txt"],
                                               ["res/toy_translation/zh.txt", "res/toy_translation/zh.txt"])

                train_sentence_loader = copy.deepcopy(sentence_loader).config(True, batch_size=batch)
                eval_sentence_loader = copy.deepcopy(sentence_loader).config(False, batch_size=batch)

<<<<<<< HEAD
                model = Transformer(batch=batch, sentence_len=train_sentence_loader.max_sentence_len,
                                    n_inputs=word_vector_size,
                                    n_heads=n_heads, vocab_len=len(train_sentence_loader.tgt_word2vec.wv.key_to_index),
                                    hidden_feedforward=256)
                optimizer = Adam(parameters=model.parameters(), beta=(0.9, 0.98), d_model=word_vector_size,
                                 warmup_step=400)
                model_save_path = f"res/toy_translation/model/w={word_vector_size}_h={n_heads}_e={epochs}.pkl"
                trainer = Trainer(model=model, optimizer=optimizer, loss_fun=multi_classification_cross_entropy_loss,
                                  transformer=True,
                                  config={
                                      'batch_size': batch,
                                      'epochs': epochs,
                                      'shuffle': False,
                                      'save_path': model_save_path
                                  })
                trainer.train(train_sentence_loader, eval_sentence_loader)
=======
    model = Transformer(batch=batch, sentence_len=train_sentence_loader.max_sentence_len, n_inputs=word_vector_size,
                        n_heads=n_heads, vocab_len=len(train_sentence_loader.tgt_word2vec.wv.key_to_index),
                        hidden_feedforward=256)
    optimizer = Adam(parameters=model.parameters(), beta=(0.9, 0.98), d_model=word_vector_size, warmup_step=400)
    model_save_path = "tmp/translation_simple.pkl"
    trainer = Trainer(model=model, optimizer=optimizer, loss_fun=multi_classification_cross_entropy_loss,
                      transformer=True,
                      config={
                          'batch_size': batch,
                          'epochs': 10,
                          'shuffle': False,
                          'save_path': model_save_path
                      })
    trainer.train(train_sentence_loader, eval_sentence_loader)
    trainer.save_img()
>>>>>>> ca95a4e4cf8dfd9825fed07c8e75badf9c03c3b2
