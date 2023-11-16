import numpy as np
from tqdm import tqdm

import streamlit as st

from config import Config
from lightGE.core import Tensor, MNIST
from lightGE.data import DataLoader
from lightGE.data.mnist import MnistDataset
from lightGE.utils import SGD, Trainer, nll_loss


def evaluate(model, dataset):
    model.eval()
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
    correct = 0
    bar = tqdm.tqdm(dataloader)
    i = 0
    for x, y in bar:
        y_pred = model(Tensor(x))
        y_pred = np.argmax(y_pred.data, axis=1)
        y = np.argmax(y.data, axis=1)
        correct += np.sum(y_pred == y)
        i += 128
        bar.set_description("acc: {}".format(correct / i))
    return correct / len(dataset)


with st.sidebar:
    dataDir = st.text_input('**数据路径：**', value="./res/mnist/", placeholder="Type dataset path...")
    epochs = st.number_input("**选择epochs大小:**", value=10, placeholder="Type a number...")
    optimizer = st.selectbox('**选择优化器:**', ('SGD', 'Adam', 'AdaGrad', 'RMSprop', 'SGDMomentum'))
    save_model = st.checkbox('*Save the model*')
    checked = st.button(':sparkles: :rainbow[Start Train]')

    if checked:
        start = True
        config = Config(dataset='MnistDataset', dataDir=dataDir, model='MNIST', epochs=epochs, optimizer=optimizer, loss="nll_loss")
        mnist_dataset = config.dataset
        m = config.model
        trainer = config.trainer

        train_dataset, eval_dataset = mnist_dataset.split(0.7)
        trainer.train(train_dataset, eval_dataset)
        end = True
        evaluate(trainer.m, eval_dataset)
