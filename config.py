from lightGE.data.mnist import MnistDataset
from lightGE.utils import OptimizerFactory, Trainer, SGD, nll_loss
from lightGE.core import MNIST


class Config:

    def __init__(self, dataset, dataDir, model, epochs, optimizer, loss):
        self.dataset = self.getDataset(dataset)
        self.dataset.load_data(dataDir)
        self.model = self.getModel(model)
        self.opt = self.getOptimizer(optimizer)
        self.loss = eval(loss)
        self.trainer = self.getTrainer(epochs)

    def getDataset(self, dataset):
        return eval(dataset)()

    def getModel(self, model):
        return eval(model)()

    def getOptimizer(self, optimizer):
        return OptimizerFactory(parameters=self.model.parameters(), lr=0.01).generate(optimizer)

    def getTrainer(self, epochs):
        cache_path = 'tmp/mnist.pkl'
        trainer = Trainer(model=self.model, optimizer=self.opt, loss_fun=self.loss,
                          config={'batch_size': 32,
                                  'epochs': epochs,
                                  'shuffle': False,
                                  'save_path': cache_path})
        return trainer