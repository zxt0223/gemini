import torch
import torch.nn as nn
import torch.nn.functional as F

# 注意力模块
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))

# 创新多尺度物理块
class MultiScalePhysicsBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScalePhysicsBlock, self).__init__()
        self.crackle_stream = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.wheeze_stream = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=(3, 3), padding=(2, 2), dilation=(2, 2), bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        merged = torch.cat([self.crackle_stream(x), self.wheeze_stream(x)], dim=1)
        return F.relu(self.fusion_bn(self.fusion_conv(merged)))

# 主干网络
class InnovativeResNet(nn.Module):
    def __init__(self, num_classes=4):
        super(InnovativeResNet, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = MultiScalePhysicsBlock(32, 64)
        self.layer2 = MultiScalePhysicsBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.layer3 = MultiScalePhysicsBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.ca = ChannelAttention(256)
        self.sa = SpatialAttention()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.7), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.ca(x) * x
        x = self.sa(x) * x
        x = self.global_pool(x)
        return self.classifier(torch.flatten(x, 1))


# ==========================================
# 变体 1：BaselineNet (最普通的基线模型)
# 阉割了：双流多尺度物理块、通道注意力、空间注意力
# 作用：代表传统的、没有医学机理的普通 CNN
# ==========================================
class SimpleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SimpleBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class BaselineNet(nn.Module):
    def __init__(self, num_classes=4):
        super(BaselineNet, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        # 用普通卷积块替换了你的双流物理块
        self.layer1 = SimpleBlock(32, 64)
        self.layer2 = SimpleBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.layer3 = SimpleBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # 彻底删除了注意力机制 (self.ca 和 self.sa)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.global_pool(x)
        return self.classifier(torch.flatten(x, 1))

# ==========================================
# 变体 2：DualStreamNet (只有双流，没有注意力)
# 阉割了：通道注意力、空间注意力
# 作用：证明注意力机制确实帮模型排除了底噪干扰
# ==========================================
class DualStreamNet(nn.Module):
    def __init__(self, num_classes=4):
        super(DualStreamNet, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        # 保留了你的创新：双流物理块
        self.layer1 = MultiScalePhysicsBlock(32, 64)
        self.layer2 = MultiScalePhysicsBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.layer3 = MultiScalePhysicsBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # 删除了注意力机制
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.global_pool(x)
        return self.classifier(torch.flatten(x, 1))