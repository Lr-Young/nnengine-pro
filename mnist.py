import tqdm

from lightGE.data.dataloader import Dataset
from lightGE.core import Tensor, Model, Conv2d, Linear, ReLu, Dropout2d, MaxPool2d, Sequential
from lightGE.utils import SGD, Trainer, nll_loss, crossEntropyLoss
import numpy as np
import gzip
from lightGE.data import DataLoader
from lightGE.core.mnist import MNIST
from lightGE.data.mnist import MnistDataset


class MyMNIST(Model):
    def __init__(self):
        super(MyMNIST, self).__init__()

        self.conv1 = Sequential(
            [Conv2d(1, 10, filter_size=5),
             MaxPool2d(filter_size=2),
             ReLu()])

        self.conv2 = Sequential([
            Conv2d(10, 20, filter_size=5),
            Dropout2d(),
            MaxPool2d(filter_size=2),
            ReLu()])
        self.fc1 = Sequential([Linear(320, 50), ReLu()])
        self.fc2 = Sequential([Dropout2d(), Linear(50, 10)])

    def forward(self, x: Tensor):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.reshape((x.shape[0], -1))
        x = self.fc1(x)
        x = self.fc2(x)
        return x.softmax()

    def predict(self, input: Tensor):
        return self.forward(input)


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

    m = MyMNIST()
    opt = SGD(parameters=m.parameters(), lr=0.05)

    cache_path = 'tmp/mymnist.model'
    train_dataset, eval_dataset = mnist_dataset.scaled_split(0.7)
    train_dataloader = DataLoader(train_dataset, 128, shuffle=False)
    eval_dataloader = DataLoader(eval_dataset, 128, shuffle=False)
    trainer = Trainer(model=m, optimizer=opt, loss_fun=crossEntropyLoss,
                      config={'batch_size': 128,
                              'epochs': 3,
                              'shuffle': True,
                              'save_path': cache_path})

    trainer.train(train_dataloader, eval_dataloader)
    evaluate(m, eval_dataset)
