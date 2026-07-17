from typing import Tuple

import torch
import torch.nn as nn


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
    """显式 mean/amax 聚合，避免确定性池化反向警告。"""

    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()

        hidden = max(8, channels // ratio)

        self.mlp = nn.Sequential(
            nn.Conv2d(
                channels,
                hidden,
                kernel_size=1,
                bias=True,
            ),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden,
                channels,
                kernel_size=1,
                bias=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(
            dim=(-2, -1),
            keepdim=True,
        )

        mx = x.amax(
            dim=(-2, -1),
            keepdim=True,
        )

        gate = torch.sigmoid(
            self.mlp(avg) + self.mlp(mx)
        )

        return x * gate


class SpatialAttention(nn.Module):
    def __init__(
        self,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        avg = x.mean(
            dim=1,
            keepdim=True,
        )

        mx = x.amax(
            dim=1,
            keepdim=True,
        )

        gate = torch.sigmoid(
            self.conv(
                torch.cat(
                    [avg, mx],
                    dim=1,
                )
            )
        )

        return x * gate


class CBAM(nn.Module):
    def __init__(
        self,
        channels: int,
    ) -> None:
        super().__init__()

        self.channel = ChannelAttention(
            channels
        )

        self.spatial = SpatialAttention()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.channel(x)
        x = self.spatial(x)

        return x


class MultiScaleResidualBlock(nn.Module):
    """
    双流多尺度残差块：

    Crackle 分支：
        使用非对称卷积，强调短时瞬态结构。

    Wheeze 分支：
        使用时间方向扩张卷积，扩大持续声音感受野。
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

        self.crackle_stream = nn.Sequential(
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

        self.wheeze_stream = nn.Sequential(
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

        self.fusion = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=1,
            activation=False,
        )

        if (
            in_channels != out_channels
            or stride != (1, 1)
        ):
            self.shortcut = ConvBNAct(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                activation=False,
            )
        else:
            self.shortcut = nn.Identity()

        if dropout > 0:
            self.dropout = nn.Dropout2d(
                dropout
            )
        else:
            self.dropout = nn.Identity()

        self.activation = nn.SiLU(
            inplace=True
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.shortcut(x)

        crackle_feature = (
            self.crackle_stream(x)
        )

        wheeze_feature = (
            self.wheeze_stream(x)
        )

        merged = torch.cat(
            [
                crackle_feature,
                wheeze_feature,
            ],
            dim=1,
        )

        merged = self.fusion(merged)
        merged = self.dropout(merged)

        return self.activation(
            merged + residual
        )


class InnovativeResNet(nn.Module):
    """
    无 DANN 的双流残差注意力网络
    + 训练期病理属性辅助头。

    主分类头：
        Normal / Crackle / Wheeze / Both

    属性辅助头：
        Crackle-present
        Wheeze-present

    属性头只参与训练辅助监督，
    不参与最终四分类决策。
    """

    def __init__(
        self,
        num_classes: int = 4,
        num_devices: int = 4,
        feature_dim: int = 256,
    ) -> None:
        super().__init__()

        # 仅保留参数兼容性。
        del num_devices

        self.feature_dim = int(
            feature_dim
        )

        self.stem = nn.Sequential(
            ConvBNAct(
                1,
                32,
                kernel_size=(7, 7),
                stride=(2, 1),
                padding=(3, 3),
            ),
            nn.MaxPool2d(
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=1,
            ),
        )

        self.stage1 = nn.Sequential(
            MultiScaleResidualBlock(
                32,
                64,
                time_dilation=2,
                dropout=0.05,
            ),
            MultiScaleResidualBlock(
                64,
                64,
                time_dilation=3,
                dropout=0.05,
            ),
        )

        self.stage2 = nn.Sequential(
            MultiScaleResidualBlock(
                64,
                128,
                stride=(2, 2),
                time_dilation=3,
                dropout=0.08,
            ),
            MultiScaleResidualBlock(
                128,
                128,
                time_dilation=4,
                dropout=0.08,
            ),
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

        self.attention = CBAM(
            feature_dim
        )

        pooled_dim = (
            feature_dim * 2
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(
                pooled_dim
            ),
            nn.Dropout(0.35),
            nn.Linear(
                pooled_dim,
                128,
            ),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(
                128,
                num_classes,
            ),
        )

        # 属性头只在训练时提供辅助监督。
        self.attribute_classifier = (
            nn.Sequential(
                nn.LayerNorm(
                    pooled_dim
                ),
                nn.Dropout(0.20),
                nn.Linear(
                    pooled_dim,
                    96,
                ),
                nn.SiLU(inplace=True),
                nn.Dropout(0.10),
                nn.Linear(
                    96,
                    2,
                ),
            )
        )

        self._initialize_weights()

    def _initialize_weights(
        self,
    ) -> None:
        for module in self.modules():
            if isinstance(
                module,
                nn.Conv2d,
            ):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.BatchNorm2d,
            ):
                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

            elif isinstance(
                module,
                nn.Linear,
            ):
                nn.init.trunc_normal_(
                    module.weight,
                    std=0.02,
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

    def extract_feature_map(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.attention(x)

        return x

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        feature_map = (
            self.extract_feature_map(x)
        )

        avg = feature_map.mean(
            dim=(-2, -1)
        )

        mx = feature_map.amax(
            dim=(-2, -1)
        )

        return torch.cat(
            [avg, mx],
            dim=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attributes: bool = False,
    ):
        features = (
            self.extract_features(x)
        )

        class_logits = (
            self.classifier(features)
        )

        if not return_attributes:
            return class_logits

        attribute_logits = (
            self.attribute_classifier(
                features
            )
        )

        return (
            class_logits,
            attribute_logits,
        )


PathologyAwareResNet = InnovativeResNet


class BaselineNet(nn.Module):
    """普通 CNN 消融基线。"""

    def __init__(
        self,
        num_classes: int = 4,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            ConvBNAct(
                1,
                32,
                5,
                stride=2,
                padding=2,
            ),
            nn.MaxPool2d(2),
            ConvBNAct(
                32,
                64,
                3,
                padding=1,
            ),
            nn.MaxPool2d(2),
            ConvBNAct(
                64,
                128,
                3,
                padding=1,
            ),
            nn.MaxPool2d(2),
            ConvBNAct(
                128,
                256,
                3,
                padding=1,
            ),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(
                256,
                num_classes,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.features(x)

        return self.classifier(x)


class DualStreamNet(nn.Module):
    """
    保留双流残差块，
    移除 CBAM 和属性辅助头。
    """

    def __init__(
        self,
        num_classes: int = 4,
    ) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            ConvBNAct(
                1,
                32,
                7,
                stride=(2, 1),
                padding=3,
            ),
            nn.MaxPool2d(
                3,
                stride=2,
                padding=1,
            ),
        )

        self.blocks = nn.Sequential(
            MultiScaleResidualBlock(
                32,
                64,
            ),
            MultiScaleResidualBlock(
                64,
                128,
                stride=(2, 2),
                time_dilation=3,
            ),
            MultiScaleResidualBlock(
                128,
                256,
                stride=(2, 2),
                time_dilation=4,
            ),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(
                256,
                num_classes,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)

        return self.classifier(x)