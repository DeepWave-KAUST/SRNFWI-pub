import numpy as np
import random
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import torchvision.utils
import torch
from torch.autograd import Variable
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
import torch.nn.init as init

# Initialization of network parameters
def weights_init(m, leak_value):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        if m.weight is not None:
            init.xavier_uniform_(m.weight, gain= leak_value)
        if m.bias is not None:
            init.constant_(m.bias, 0.0)

    if isinstance(m, nn.Linear):
        if m.weight is not None:
            init.xavier_uniform_(m.weight, gain= leak_value)
        if m.bias is not None:
            init.constant_(m.bias, 0.0)


# ================= Double Conv Block =================
class DoubleConv(nn.Module):
    """(Conv2d + BN + LeakyReLU) * 2"""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, negative_slope=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.LeakyReLU(negative_slope)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return x

# ================= DeDouble Conv Block =================
class DeDoubleConv(nn.Module):
    """(Conv2d + BN + LeakyReLU) * 2"""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, negative_slope=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.LeakyReLU(negative_slope)

        self.conv2 = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return x
    
# ================= Upsampling Module (Symmetric Version) =================
class Up(nn.Module):
    """Upsampling + Double Convolution"""
    def __init__(self, in_ch, out_ch, bilinear=True, negative_slope=0.5):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)

        # Apply two convolutional layers after upsampling
        self.conv = DeDoubleConv(in_ch, out_ch, negative_slope=negative_slope)

    def forward(self, x):
        x = self.up(x)
        x = self.conv(x)
        return x
    

# =================  SiameseConvVAE =================
class SiameseConvVAE(nn.Module):
    def __init__(self, D1=16, bilinear=True):
        super().__init__()
        self.D1 = D1
        self.bilinear = bilinear

        # ================= Encoder =================
        self.cnn1 = DoubleConv(1, self.D1)
        self.cnn2 = DoubleConv(self.D1, 2*self.D1)
        self.cnn3 = DoubleConv(2*self.D1, 4*self.D1)
        self.cnn4 = DoubleConv(4*self.D1, 8*self.D1)
        self.cnn5 = DoubleConv(8*self.D1, 16*self.D1)
        self.cnn6 = DoubleConv(16*self.D1, 32*self.D1)
        
        # Pooling
        self.P1 = nn.MaxPool2d(2, stride=2)
        self.P2 = nn.MaxPool2d(2, stride=2)
        self.P3 = nn.MaxPool2d(2, stride=2)
        self.P4 = nn.MaxPool2d(2, stride=2)
        self.P5 = nn.MaxPool2d(2, stride=2)
        self.P6 = nn.MaxPool2d(2, stride=2)
        
        # ================= Decoder =================
        self.up6 = Up(32*self.D1, 16*self.D1, bilinear)
        self.up5 = Up(16*self.D1, 8*self.D1, bilinear)
        self.up4 = Up(8*self.D1, 4*self.D1, bilinear)
        self.up3 = Up(4*self.D1, 2*self.D1, bilinear)
        self.up2 = Up(2*self.D1, self.D1, bilinear)
        self.up1 = Up(self.D1, 1, bilinear)        
        self.outc = nn.Conv2d(1, 1, kernel_size=1)

    def encode(self, x):
        out1 = self.P1(self.cnn1(x))
        out2 = self.P2(self.cnn2(out1))
        out3 = self.P3(self.cnn3(out2))
        out4 = self.P4(self.cnn4(out3))
        # out5 = self.P5(self.cnn5(out4))
        # out6 = self.P6(self.cnn6(out5))
        return out4

    def decode(self, x):
        # x = self.up6(x)
        # x = self.up5(x)
        x = self.up4(x)
        x = self.up3(x)
        x = self.up2(x)
        x = self.up1(x)
        x = self.outc(x)
        return x

    def forward(self, x):
        enc = self.encode(x)
        recon = self.decode(enc)
        
        if recon.shape != x.shape:
            recon = F.interpolate(recon, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return recon + x
