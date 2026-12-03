import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_big import BigDigitNet, count_params

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

MEAN, STD = (0.1307,), (0.3081,)
EPOCHS = 3
BATCH = 256
LR = 1e-3
MIN_PARAMS = 1_000_000_000
os.makedirs("models", exist_ok=True)

train_tf = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_set = datasets.MNIST("./data", train=True, download=True, transform=train_tf)
test_set = datasets.MNIST("./data", train=False, download=True, transform=test_tf)
train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=512, num_workers=0)

model = BigDigitNet().to(device)
n_params = count_params(model)
print(f"Parameters: {n_params:,}")
assert n_params >= MIN_PARAMS, "Parameter count is below one billion"

# Adafactor is used because AdamW does not fit in a 15 GB T4 GPU
opt = torch.optim.Adafactor(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=LR * 3, total_steps=EPOCHS * len(train_loader),
    cycle_momentum=False)  # Adafactor has no momentum parameter
crit = nn.CrossEntropyLoss(label_smoothing=0.05)

for ep in range(EPOCHS):
    model.train()
    total, start = 0.0, time.time()
    for step, (x, y) in enumerate(train_loader, 1):
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item()
        if step % 50 == 0:
            print(f"  epoch {ep+1} step {step}/{len(train_loader)}")
    print(f"epoch {ep+1}/{EPOCHS} loss={total/len(train_loader):.4f} "
          f"time={time.time()-start:.0f}s")
    torch.save(model.state_dict(), "models/big_mnist.pth")  # save after every epoch

model.eval()
correct = 0
with torch.no_grad():
    for x, y in test_loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
print(f"MNIST test accuracy: {100 * correct / len(test_set):.2f}%")
print("saved: models/big_mnist.pth")