from torch import nn

class NCESoftmaxLoss(nn.Module):
    def __init__(self):
        super(NCESoftmaxLoss, self).__init__()


    def forward(self, x):
        x = x.softmax(1)
        return -x[:, 0].log().mean()