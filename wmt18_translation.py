import pickle

from lightGE.data.sentenceloader import SentenceLoader
from lightGE.core.transformer.transformer import Transformer
from lightGE.utils.optimizer import SGD
from lightGE.utils.trainer import Trainer
from lightGE.utils.loss import multi_classification_cross_entropy_loss

def predict(english):
    st = "[START] " + english + " [END]"



if __name__ == "__main__":
    word_vector_size = 512
    n_heads = 8
    batch = 5
    sentence_loader = SentenceLoader(batch_size=batch, word_vector_size=word_vector_size)
    sentence_loader.load_sentences('res/simple_translation/simple_translation_en.txt',
                                   'res/simple_translation/simple_translation_zh.txt')

    model = Transformer(batch=batch, sentence_len=sentence_loader.max_sentence_len, n_inputs=word_vector_size,
                        n_heads=n_heads, vocab_len=len(sentence_loader.tgt_word2vec.wv.key_to_index))
    optimizer = SGD(parameters=model.parameters(), lr=0.003)
    model_save_path = "tmp/translation_model.pkl"
    trainer = Trainer(model=model, optimizer=optimizer, loss_fun=multi_classification_cross_entropy_loss,
                      transformer=True,
                      config={
                          'batch_size': batch,
                          'epochs': 20,
                          'shuffle': False,
                          'save_path': model_save_path
                      })
    trainer.train(sentence_loader, sentence_loader)
