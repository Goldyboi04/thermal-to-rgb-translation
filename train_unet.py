import os
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

class ThermalRGBDataset(Dataset):
    def __init__(self, thermal_dir, rgb_dir, t_tf, r_tf):
        self.thermal_dir = thermal_dir
        self.rgb_dir = rgb_dir
        self.files = sorted(os.listdir(thermal_dir))
        self.t_tf = t_tf
        self.r_tf = r_tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        t = Image.open(os.path.join(self.thermal_dir, name)).convert("L")
        r = Image.open(os.path.join(self.rgb_dir, name)).convert("RGB")
        return self.t_tf(t), self.r_tf(r)

img_size = 256

thermal_tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

rgb_tf = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

train_ds = ThermalRGBDataset(
    "dataset/train/thermal",
    "dataset/train/rgb",
    thermal_tf,
    rgb_tf
)

test_ds = ThermalRGBDataset(
    "dataset/test/thermal",
    "dataset/test/rgb",
    thermal_tf,
    rgb_tf
)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True)
            )

        self.e1 = block(1, 64)
        self.e2 = block(64, 128)
        self.e3 = block(128, 256)
        self.e4 = block(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.b = block(512, 1024)

        self.u4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.d4 = block(1024, 512)
        self.u3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.d3 = block(512, 256)
        self.u2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.d2 = block(256, 128)
        self.u1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.d1 = block(128, 64)

        self.out = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))

        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return torch.tanh(self.out(d1))

model = UNet().to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

epochs = 20

for epoch in range(epochs):
    model.train()
    loss_sum = 0

    for t, r in train_loader:
        t, r = t.to(device), r.to(device)
        p = model(t)
        loss = criterion(p, r)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()

    print(f"Epoch {epoch+1}/{epochs}  L1 Loss: {loss_sum/len(train_loader):.4f}")

torch.save(model.state_dict(), "unet_baseline.pth")

model.eval()
t, r = next(iter(test_loader))
t = t.to(device)

with torch.no_grad():
    p = model(t).cpu()

def denorm(x):
    return (x + 1) / 2

plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.imshow(t[0][0].cpu(), cmap="gray")
plt.axis("off")
plt.title("Thermal")

plt.subplot(1,3,2)
plt.imshow(denorm(r[0]).permute(1,2,0))
plt.axis("off")
plt.title("Ground Truth")

plt.subplot(1,3,3)
plt.imshow(denorm(p[0]).permute(1,2,0))
plt.axis("off")
plt.title("U-Net Output")

plt.show()
