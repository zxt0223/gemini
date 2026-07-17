from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """不调用 adaptive_max_pool2d，避免确定性反向警告。"""

    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        hidden = max(8, channels // ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(-2, -1), keepdim=True)
        mx = x.amax(dim=(-2, -1), keepdim=True)
        gate = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * gate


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
        gate = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * gate


class CBAM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class MultiScaleResidualBlock(nn.Module):
    """
    病理声学启发的双流残差块：
    - Crackle 路径使用非对称局部卷积，强调短时瞬态结构；
    - Wheeze 路径使用时间方向扩张卷积，建模持续性结构。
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
        merged = torch.cat(
            [self.crackle_stream(x), self.wheeze_stream(x)],
            dim=1,
        )
        merged = self.dropout(self.fusion(merged))
        return self.activation(merged + residual)


class TemporalAttentionPool(nn.Module):
    """对时间序列学习事件权重，避免短暂异常被全局平均稀释。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.encoder = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.attention = nn.Conv1d(out_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        weights = torch.softmax(self.attention(encoded), dim=-1)
        pooled = (encoded * weights).sum(dim=-1)
        return pooled, weights


class InnovativeResNet(nn.Module):
    """
    病理属性解耦与组合一致性网络。

    输出：
      class_logits: [B, 4]
      attribute_logits: [B, 2]，顺序为 Crackle-present、Wheeze-present

    短时间尺度属性分支用于 Crackle；长时间尺度属性分支用于 Wheeze。
    """

    def __init__(
        self,
        num_classes: int = 4,
        num_devices: int = 4,  # 仅为兼容旧调用，本模型不使用 DANN。
        feature_dim: int = 256,
        temporal_dim: int = 128,
    ) -> None:
        super().__init__()
        del num_devices

        self.feature_dim = int(feature_dim)
        self.temporal_dim = int(temporal_dim)

        # 优先压缩频率维，保留更多时间分辨率。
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

        # Crackle：短时、局部事件。
        self.crackle_temporal = TemporalAttentionPool(
            in_channels=feature_dim,
            out_channels=temporal_dim,
            kernel_size=3,
            dilation=1,
            dropout=0.10,
        )

        # Wheeze：长时、持续事件。
        self.wheeze_temporal = TemporalAttentionPool(
            in_channels=feature_dim,
            out_channels=temporal_dim,
            kernel_size=5,
            dilation=3,
            dropout=0.10,
        )

        shared_dim = feature_dim * 2
        fused_dim = shared_dim + temporal_dim * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.30),
            nn.Linear(fused_dim, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(192, num_classes),
        )

        self.crackle_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Dropout(0.15),
            nn.Linear(temporal_dim, 1),
        )
        self.wheeze_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Dropout(0.15),
            nn.Linear(temporal_dim, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.attention(x)

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature_map = self.extract_feature_map(x)

        global_avg = feature_map.mean(dim=(-2, -1))
        global_max = feature_map.amax(dim=(-2, -1))
        global_features = torch.cat([global_avg, global_max], dim=1)

        temporal = feature_map.mean(dim=2)  # [B, C, T]
        crackle_features, _ = self.crackle_temporal(temporal)
        wheeze_features, _ = self.wheeze_temporal(temporal)

        fused = torch.cat(
            [global_features, crackle_features, wheeze_features],
            dim=1,
        )
        return fused, crackle_features, wheeze_features

    def forward(
        self,
        x: torch.Tensor,
        return_attributes: bool = False,
    ):
        fused, crackle_features, wheeze_features = self.extract_features(x)
        class_logits = self.classifier(fused)
        attribute_logits = torch.cat(
            [
                self.crackle_head(crackle_features),
                self.wheeze_head(wheeze_features),
            ],
            dim=1,
        )

        if return_attributes:
            return class_logits, attribute_logits
        return class_logits


# 更清晰的论文命名别名。
PathologyAwareResNet = InnovativeResNet


class BaselineNet(nn.Module):
    """普通 CNN 消融基线。"""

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
    """保留双流残差块但移除属性头和 CBAM 的消融模型。"""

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