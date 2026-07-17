from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def gradient_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReversalFunction.apply(x, lambd)


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        activation: bool = True,
    ) -> None:
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 显式按空间维聚合，避免 adaptive_max_pool2d_backward_cuda
        # 在确定性模式下发出非确定性实现警告。
        avg = self.mlp(x.mean(dim=(-2, -1), keepdim=True))
        mx = self.mlp(x.amax(dim=(-2, -1), keepdim=True))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        attention = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attention


class CBAM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class MultiScaleResidualBlock(nn.Module):
    """
    双流多尺度残差块：
    - Crackle 分支强调短时、局部瞬态结构。
    - Wheeze 分支使用时间方向扩张卷积，扩大连续音感受野。
    - 真正加入 shortcut，解决原模型名为 ResNet 但没有残差的问题。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int] = (1, 1),
        time_dilation: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        branch_channels = out_channels // 2

        self.crackle = nn.Sequential(
            ConvBNAct(
                in_channels,
                branch_channels,
                kernel_size=(1, 5),
                stride=stride,
                padding=(0, 2),
            ),
            ConvBNAct(
                branch_channels,
                branch_channels,
                kernel_size=(5, 1),
                padding=(2, 0),
            ),
        )

        self.wheeze = nn.Sequential(
            ConvBNAct(
                in_channels,
                branch_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, time_dilation),
                dilation=(1, time_dilation),
            ),
            ConvBNAct(
                branch_channels,
                branch_channels,
                kernel_size=(3, 3),
                padding=(1, time_dilation),
                dilation=(1, time_dilation),
            ),
        )

        self.fuse = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=1,
            activation=False,
        )

        if in_channels != out_channels or stride != (1, 1):
            self.shortcut = ConvBNAct(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                activation=False,
            )
        else:
            self.shortcut = nn.Identity()

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        merged = torch.cat([self.crackle(x), self.wheeze(x)], dim=1)
        merged = self.dropout(self.fuse(merged))
        return self.activation(merged + residual)


class InnovativeResNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        num_devices: int = 4,
        feature_dim: int = 256,
    ) -> None:
        super().__init__()

        # 频率方向先降采样，时间方向保留更多分辨率。
        self.stem = nn.Sequential(
            ConvBNAct(1, 32, kernel_size=(7, 7), stride=(2, 1), padding=(3, 3)),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2), padding=1),
        )

        self.stage1 = nn.Sequential(
            MultiScaleResidualBlock(32, 64, time_dilation=2, dropout=0.05),
            MultiScaleResidualBlock(64, 64, time_dilation=3, dropout=0.05),
        )
        self.stage2 = nn.Sequential(
            MultiScaleResidualBlock(
                64,
                128,
                stride=(2, 2),
                time_dilation=3,
                dropout=0.08,
            ),
            MultiScaleResidualBlock(128, 128, time_dilation=4, dropout=0.08),
        )
        self.stage3 = nn.Sequential(
            MultiScaleResidualBlock(
                128,
                feature_dim,
                stride=(2, 2),
                time_dilation=4,
                dropout=0.10,
            ),
            MultiScaleResidualBlock(
                feature_dim,
                feature_dim,
                time_dilation=6,
                dropout=0.10,
            ),
        )

        self.attention = CBAM(feature_dim)
        pooled_dim = feature_dim * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(0.35),
            nn.Linear(pooled_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

        self.device_classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_devices),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.attention(x)
        avg = x.mean(dim=(-2, -1))
        mx = x.amax(dim=(-2, -1))
        return torch.cat([avg, mx], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        grl_lambda: float = 0.0,
        return_device: bool = False,
    ):
        features = self.extract_features(x)
        class_logits = self.classifier(features)

        if not return_device:
            return class_logits

        reversed_features = gradient_reverse(features, grl_lambda)
        device_logits = self.device_classifier(reversed_features)
        return class_logits, device_logits


class BaselineNet(nn.Module):
    """用于消融实验的普通 CNN。"""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct(1, 32, 5, stride=2, padding=2),
            nn.MaxPool2d(2),
            ConvBNAct(32, 64, 3, padding=1),
            nn.MaxPool2d(2),
            ConvBNAct(64, 128, 3, padding=1),
            nn.MaxPool2d(2),
            ConvBNAct(128, 256, 3, padding=1),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class DualStreamNet(nn.Module):
    """保留双流残差块但移除 CBAM 的消融模型。"""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(1, 32, 7, stride=(2, 1), padding=3),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.blocks = nn.Sequential(
            MultiScaleResidualBlock(32, 64),
            MultiScaleResidualBlock(64, 128, stride=(2, 2), time_dilation=3),
            MultiScaleResidualBlock(128, 256, stride=(2, 2), time_dilation=4),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.blocks(self.stem(x)))
