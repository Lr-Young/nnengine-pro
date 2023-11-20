import tqdm

import lry_test
from lightGE.data.dataloader import Dataset
from lightGE.core import Tensor, Model, Conv2d, Linear, ReLu, Dropout2d, MaxPool2d, Sequential
from lightGE.utils import SGD, Trainer, nll_loss
import numpy as np
import gzip
from lightGE.data import DataLoader
from lightGE.core.mnist import MNIST
from lightGE.data.mnist import MnistDataset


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


if __name__ == '__main__':
    mnist_dataset = MnistDataset()
    mnist_dataset.load_data('./res/mnist/')

    m = MNIST()
    opt = SGD(parameters=m.parameters(), lr=0.01)

    cache_path = 'tmp/mnist.pkl'
    for ration in [1.0, 0.8, 0.6, 0.4, 0.2]:
        lry_test.FileLogger.new_file()
        train_dataset, eval_dataset = mnist_dataset.scaled_split(0.7, ration)
        trainer = Trainer(model=m, optimizer=opt, loss_fun=nll_loss,
                          config={'batch_size': 128,
                                  'epochs': 2,
                                  'shuffle': False,
                                  'save_path': cache_path})

        trainer.train(train_dataset, eval_dataset)
    # trainer.load_model('./tmp/mnist_bst.pkl')
    # trainer.train(train_dataset, eval_dataset)
    evaluate(trainer.m, eval_dataset)
