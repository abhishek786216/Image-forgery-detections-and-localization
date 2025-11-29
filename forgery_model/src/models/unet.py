import torch
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.seq(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, base_ch=32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_ch)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch, base_ch*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*2, base_ch*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*4, base_ch*8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*8, base_ch*16))

        self.up1 = nn.ConvTranspose2d(base_ch*16, base_ch*8, 2, stride=2)
        self.dc1 = DoubleConv(base_ch*16, base_ch*8)
        self.up2 = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, stride=2)
        self.dc2 = DoubleConv(base_ch*8, base_ch*4)
        self.up3 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
        self.dc3 = DoubleConv(base_ch*4, base_ch*2)
        self.up4 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)
        self.dc4 = DoubleConv(base_ch*2, base_ch)

        self.outc = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        u1 = self.up1(x5)
        u1 = torch.cat([u1, x4], dim=1)
        u1 = self.dc1(u1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, x3], dim=1)
        u2 = self.dc2(u2)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, x2], dim=1)
        u3 = self.dc3(u3)
        u4 = self.up4(u3)
        u4 = torch.cat([u4, x1], dim=1)
        u4 = self.dc4(u4)
        return self.outc(u4)

if __name__ == '__main__':
    net = UNet(in_channels=10)
    dummy = torch.randn(1,10,256,256)
    out = net(dummy)
    print('Output shape:', out.shape)
