import streamlit as st
from lightGE.data.sentenceloader import SentenceLoader
from lightGE.core.transformer.transformer import Transformer
from lightGE.utils.optimizer import Adam
from lightGE.utils.trainer import Trainer
from lightGE.utils.loss import multi_classification_cross_entropy_loss
import copy

title = 'Transformer Train'
st.set_page_config(page_title=title, page_icon=":eyeglasses:")

with st.sidebar:
    tab_train, tab_eval = st.tabs(["模型训练", "模型预测"])
    with tab_train:
        dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
        epochs = st.number_input("**选择epochs大小:**", value=10, placeholder="Type a number...")
        batch = st.number_input("**选择batch大小:**", value=100, placeholder="Type a number...")
        word_vector_size = st.number_input("**选择word_vector_size大小:**", value=512, placeholder="Type a number...")
        n_heads = st.number_input("**选择n_heads大小:**", value=8, placeholder="Type a number...")
        optimizer = st.selectbox('**选择优化器:**', ('Adam', 'SGD', 'AdaGrad', 'RMSprop', 'SGDMomentum'))
        loss_func = st.selectbox('**选择损失函数:**',
                                 ('nll_loss', 'mseLoss', 'maeLoss', 'crossEntropyLoss', 'huberLoss'),
                                 help='这里是一些建议')
        save_model = st.checkbox('*Save the model*')
        check_train = st.button(':sparkles: :rainbow[Start Train]')

st.title("机器翻译任务")

if check_train:
    sentence_loader = SentenceLoader(word_vector_size=word_vector_size)
    sentence_loader.load_sentences(
        ['res/simple_translation/simple_translation_en.txt', 'res/simple_translation/val_simple_translation_en.txt'],
        ['res/simple_translation/simple_translation_zh.txt', 'res/simple_translation/val_simple_translation_zh.txt'])

    train_sentence_loader = copy.deepcopy(sentence_loader).config(True, batch_size=batch)
    eval_sentence_loader = copy.deepcopy(sentence_loader).config(False, batch_size=batch)
    model = Transformer(batch=batch, sentence_len=train_sentence_loader.max_sentence_len,
                        n_inputs=word_vector_size,
                        n_heads=n_heads, vocab_len=len(train_sentence_loader.tgt_word2vec.wv.key_to_index),
                        hidden_feedforward=2048)
    optimizer_adam = Adam(parameters=model.parameters(), beta=(0.9, 0.98), d_model=word_vector_size,
                     warmup_step=400)
    if optimizer == 'Adam':
        optimizer = Adam(parameters=model.parameters(), beta=(0.9, 0.98), d_model=word_vector_size,
                         warmup_step=400)
    model_save_path = "tmp/WMT18_model.pkl"
    trainer = Trainer(model=model, optimizer=optimizer, loss_fun=multi_classification_cross_entropy_loss,
                      transformer=True,
                      config={
                          'batch_size': batch,
                          'epochs': epochs,
                          'shuffle': False,
                          'save_path': model_save_path
                      })
    trainer.train(train_sentence_loader, eval_sentence_loader)
    trainer.save_img()
