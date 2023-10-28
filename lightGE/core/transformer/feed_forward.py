from lightGE.core.tensor import Tensor
from lightGE.core.nn import Model
from lightGE.core.nn import Linear
from lightGE.core.nn import ReLu


class FeedForward(Model):
    def __init__(self, n_inputs, hidden):
        super(FeedForward, self).__init__()
        self.n_inputs = n_inputs
        self.hidden = hidden
        self.linear1 = Linear(n_inputs, hidden)
        self.relu1 = ReLu()
        self.linear2 = Linear(hidden, n_inputs)

    def forward(self, input: Tensor) -> Tensor:
        x = self.linear1(input)
        x = self.relu1(x)
        return self.linear2(x)
