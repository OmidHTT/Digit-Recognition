import torch.nn as nn

HIDDEN = 22200   # width of each hidden layer -> 1,003,373,410 parameters
DEPTH = 4        # total number of linear layers (input + hidden + output)
DROPOUT = 0.2


class BigDigitNet(nn.Module):
    def __init__(self, hidden=HIDDEN, depth=DEPTH, dropout=DROPOUT):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(784, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = BigDigitNet()
    n = count_params(m)
    print(f"Total parameters: {n:,}  ({n / 1e9:.3f} billion)")