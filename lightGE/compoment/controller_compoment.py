import pickle

from lightGE.compoment.trainer_compoment import Trainer_Component
from lightGE.core import Tensor
from lightGE.utils.trainer_config import Trainer_Config


class Controller_Compoment:

    def __init__(self, dataset=None, dataDir=None, model=None, epochs=None, optimizer=None, loss=None, batch=None,
                 cache_path=None, sche=None, load_path=None):

        self.train_config = None
        self.load_path = load_path
        if self.load_path is not None:
            self.model = pickle.load(open(load_path, 'rb'))[0]
        else:
            self.dataset = dataset
            self.dataDir = dataDir
            self.model = model
            self.epochs = epochs
            self.optimizer = optimizer
            self.sche = sche
            self.loss = loss
            self.batch = batch
            self.cache_path = cache_path
            self.config()

    def config(self):
        self.train_config = Trainer_Config(dataset=self.dataset, dataDir=self.dataDir, model=self.model,
                                           epochs=self.epochs, optimizer=self.optimizer, loss=self.loss,
                                           batch=self.batch, cache_path=self.cache_path, sche=self.sche)

    def exec_train(self):
        trainer_compoment = Trainer_Component(self.train_config)
        trainer_compoment.train()

    def exec_predict(self, input: Tensor):
        return self.model.predict(input)
