import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchaudio import transforms as T

from dataset import ICBHIDataset
from model import InnovativeResNet


# ============================================================
# 基础配置
# ============================================================
TARGET_SEED = 24923

MODEL_PATH = (
    f"best_DS_MSAN_seed_"
    f"{TARGET_SEED}_score_0.6439.pth"
)

FALLBACK_MODEL_PATH = "best_DS_MSAN_model.pth"

AUDIO_DIR = (
    "/group/chenjinming/zxt/gemini/"
    "data/icbhi_dataset/audio_test_data"
)

CSV_PATH = (
    "/group/chenjinming/zxt/gemini/"
    "data/icbhi_dataset/metadata/metadata.csv"
)

CLASS_NAMES = [
    "Normal",
    "Crackle",
    "Wheeze",
    "Both",
]


# ============================================================
# 兼容当前 Dataset 返回多个字段
# ============================================================
def unpack_batch(batch):
    """
    兼容 Dataset 返回：

        waveform, label, metadata
        waveform, label, device, patient
        waveform, label, device, patient, filename
        ...

    评估时只使用前两个字段。
    """

    if not isinstance(batch, (tuple, list)):
        raise TypeError(
            "DataLoader 返回值必须是 tuple 或 list，"
            f"当前类型为：{type(batch)}"
        )

    if len(batch) < 2:
        raise ValueError(
            "Dataset 至少需要返回 waveform 和 label。"
        )

    waveforms = batch[0]
    labels = batch[1]

    return waveforms, labels


# ============================================================
# 兼容不同 checkpoint 格式
# ============================================================
def extract_state_dict(checkpoint):
    """
    支持：

    1. 纯 state_dict；
    2. {"state_dict": ...}；
    3. {"model_state_dict": ...}；
    4. {"selected_state_dict": ...}。
    """

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "checkpoint 必须是字典，"
            f"当前类型为：{type(checkpoint)}"
        )

    if "selected_state_dict" in checkpoint:
        state_dict = checkpoint[
            "selected_state_dict"
        ]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint[
            "state_dict"
        ]

    else:
        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]

        cleaned_state_dict[key] = value

    return cleaned_state_dict


# ============================================================
# 四分类 One-vs-Rest Macro 评分公式
# ============================================================
def calc_macro_score(y_true, y_pred):
    """
    这是当时计算 0.6439 使用的评分方式。

    每个类别分别计算：

        SE_i = TP_i / (TP_i + FN_i)
        SP_i = TN_i / (TN_i + FP_i)

    最后：

        Macro-SE = mean(SE_0, SE_1, SE_2, SE_3)
        Macro-SP = mean(SP_0, SP_1, SP_2, SP_3)

        Score = (Macro-SE + Macro-SP) / 2

    注意：
    这不是 ICBHI 官方 60/40 比赛公式。
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
    )

    sensitivity_list = []
    specificity_list = []

    total_samples = int(cm.sum())

    for class_index in range(4):
        true_positive = int(
            cm[class_index, class_index]
        )

        false_negative = int(
            cm[class_index, :].sum()
            - true_positive
        )

        false_positive = int(
            cm[:, class_index].sum()
            - true_positive
        )

        true_negative = int(
            total_samples
            - true_positive
            - false_negative
            - false_positive
        )

        sensitivity_denominator = (
            true_positive
            + false_negative
        )

        specificity_denominator = (
            true_negative
            + false_positive
        )

        sensitivity = (
            true_positive
            / sensitivity_denominator
            if sensitivity_denominator > 0
            else 0.0
        )

        specificity = (
            true_negative
            / specificity_denominator
            if specificity_denominator > 0
            else 0.0
        )

        sensitivity_list.append(
            float(sensitivity)
        )

        specificity_list.append(
            float(specificity)
        )

    macro_sensitivity = float(
        np.mean(sensitivity_list)
    )

    macro_specificity = float(
        np.mean(specificity_list)
    )

    score = (
        macro_sensitivity
        + macro_specificity
    ) / 2.0

    return (
        score,
        macro_sensitivity,
        macro_specificity,
        cm,
        sensitivity_list,
        specificity_list,
    )


# ============================================================
# 安全时间平移
# ============================================================
def safe_time_shift(
    mel_spectrograms,
    shift_frames,
):
    """
    沿时间维进行零填充平移。

    输入形状：
        [Batch, Channel, Frequency, Time]

    shift_frames > 0：
        向右平移，左侧补零。

    shift_frames < 0：
        向左平移，右侧补零。
    """

    if shift_frames == 0:
        return mel_spectrograms

    shifted = torch.zeros_like(
        mel_spectrograms
    )

    if shift_frames > 0:
        shifted[
            ...,
            shift_frames:,
        ] = mel_spectrograms[
            ...,
            :-shift_frames,
        ]

    else:
        shifted[
            ...,
            :shift_frames,
        ] = mel_spectrograms[
            ...,
            -shift_frames:,
        ]

    return shifted


# ============================================================
# 绘制混淆矩阵
# ============================================================
def plot_confusion_matrix(
    cm,
    class_names,
    png_path="confusion_matrix_06439.png",
    pdf_path="confusion_matrix_06439.pdf",
):
    """
    绘制按真实类别归一化的混淆矩阵，
    同时显示百分比和原始数量。
    """

    row_sum = cm.sum(
        axis=1,
        keepdims=True,
    )

    cm_normalized = np.divide(
        cm.astype(np.float64),
        row_sum,
        out=np.zeros_like(
            cm,
            dtype=np.float64,
        ),
        where=row_sum != 0,
    )

    annotations = np.empty_like(
        cm,
        dtype=object,
    )

    for row_index in range(
        cm.shape[0]
    ):
        for column_index in range(
            cm.shape[1]
        ):
            annotations[
                row_index,
                column_index,
            ] = (
                f"{cm_normalized[row_index, column_index]:.2%}\n"
                f"({cm[row_index, column_index]})"
            )

    plt.figure(
        figsize=(9, 7)
    )

    sns.heatmap(
        cm_normalized,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=1,
        linecolor="black",
        cbar_kws={
            "label": "Prediction proportion"
        },
    )

    plt.title(
        "Confusion Matrix of DS-MSAN",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )

    plt.ylabel(
        "True class",
        fontsize=12,
        fontweight="bold",
    )

    plt.xlabel(
        "Predicted class",
        fontsize=12,
        fontweight="bold",
    )

    plt.tight_layout()

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"✅ 混淆矩阵 PNG 已保存: {png_path}"
    )

    print(
        f"✅ 混淆矩阵 PDF 已保存: {pdf_path}"
    )


# ============================================================
# 主评估程序
# ============================================================
def evaluate_model():
    print("=" * 72)
    print("🚀 启动 DS-MSAN 0.6439 权重评估程序")
    print("=" * 72)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"运行设备: {device}"
    )

    # --------------------------------------------------------
    # 寻找目标权重
    # --------------------------------------------------------
    model_path = MODEL_PATH

    if not os.path.exists(model_path):
        print(
            "⚠️ 未找到指定的 0.6439 权重："
            f"{model_path}"
        )

        if os.path.exists(
            FALLBACK_MODEL_PATH
        ):
            model_path = (
                FALLBACK_MODEL_PATH
            )

            print(
                "⚠️ 改为加载备用权重："
                f"{model_path}"
            )

        else:
            print(
                "❌ 当前目录中也不存在备用权重："
                f"{FALLBACK_MODEL_PATH}"
            )

            print(
                "请先确认以下文件是否存在："
            )

            print(
                "  "
                "best_DS_MSAN_seed_24923_"
                "score_0.6439.pth"
            )

            return

    # --------------------------------------------------------
    # 特征提取
    #
    # 这是 0.6439 评估代码对应的参数：
    # n_mels=128
    # f_min=50
    # f_max=2500
    # --------------------------------------------------------
    mel_transform = nn.Sequential(
        T.MelSpectrogram(
            sample_rate=16000,
            n_fft=1024,
            hop_length=512,
            n_mels=128,
            f_min=50.0,
            f_max=2500.0,
        ),

        T.AmplitudeToDB(
            stype="power",
            top_db=80,
        ),
    ).to(device)

    # --------------------------------------------------------
    # 测试数据
    # --------------------------------------------------------
    print("📦 正在加载测试集...")

    test_dataset = ICBHIDataset(
        data_path=AUDIO_DIR,
        split="test",
        metadatafile=CSV_PATH,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )

    print(
        f"测试样本数: {len(test_dataset)}"
    )

    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------
    model = InnovativeResNet(
        num_classes=4
    ).to(device)

    print(
        f"🔗 正在加载权重: {model_path}"
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
    )

    state_dict = extract_state_dict(
        checkpoint
    )

    try:
        model.load_state_dict(
            state_dict,
            strict=True,
        )

    except RuntimeError as error:
        print(
            "❌ 权重与当前 model.py 不匹配。"
        )

        print(
            "这通常说明当前 model.py "
            "不是生成 0.6439 权重时的模型结构。"
        )

        raise error

    model.eval()

    # --------------------------------------------------------
    # 三视角安全 TTA
    # --------------------------------------------------------
    all_labels = []
    all_predictions = []

    print(
        "🔍 开始三视角安全 TTA 推理："
    )

    print(
        "   1. 原始频谱"
    )

    print(
        "   2. 时间轴左移 4 帧"
    )

    print(
        "   3. 时间轴右移 4 帧"
    )

    with torch.no_grad():
        for batch in test_loader:
            waveforms, labels = unpack_batch(
                batch
            )

            waveforms = waveforms.to(
                device,
                non_blocking=True,
            )

            mel_spectrograms = (
                mel_transform(
                    waveforms
                )
            )

            # 视角 1：原始频谱
            original_logits = model(
                mel_spectrograms
            )

            original_probabilities = (
                F.softmax(
                    original_logits,
                    dim=1,
                )
            )

            # 视角 2：时间轴左移 4 帧
            left_shifted_mels = (
                safe_time_shift(
                    mel_spectrograms,
                    shift_frames=-4,
                )
            )

            left_logits = model(
                left_shifted_mels
            )

            left_probabilities = (
                F.softmax(
                    left_logits,
                    dim=1,
                )
            )

            # 视角 3：时间轴右移 4 帧
            right_shifted_mels = (
                safe_time_shift(
                    mel_spectrograms,
                    shift_frames=4,
                )
            )

            right_logits = model(
                right_shifted_mels
            )

            right_probabilities = (
                F.softmax(
                    right_logits,
                    dim=1,
                )
            )

            # 三视角概率平均
            final_probabilities = (
                original_probabilities
                + left_probabilities
                + right_probabilities
            ) / 3.0

            predictions = torch.argmax(
                final_probabilities,
                dim=1,
            )

            all_predictions.extend(
                predictions.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            all_labels.extend(
                labels.detach()
                .cpu()
                .numpy()
                .tolist()
            )

    # --------------------------------------------------------
    # 指标
    # --------------------------------------------------------
    (
        score,
        macro_sensitivity,
        macro_specificity,
        cm,
        class_sensitivity,
        class_specificity,
    ) = calc_macro_score(
        all_labels,
        all_predictions,
    )

    print("\n" + "=" * 72)
    print("📋 分类报告")
    print("=" * 72)

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("=" * 72)
    print("📊 四类别 One-vs-Rest 指标")
    print("=" * 72)

    print(
        f"{'Class':<10}"
        f"{'Sensitivity':>16}"
        f"{'Specificity':>16}"
    )

    print("-" * 42)

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):
        print(
            f"{class_name:<10}"
            f"{class_sensitivity[class_index]:>16.4f}"
            f"{class_specificity[class_index]:>16.4f}"
        )

    print("-" * 42)

    print(
        f"Macro-SE : "
        f"{macro_sensitivity:.4f}"
    )

    print(
        f"Macro-SP : "
        f"{macro_specificity:.4f}"
    )

    print(
        f"最终 Score: "
        f"{score:.4f}"
    )

    print("\n混淆矩阵：")
    print(cm)

    print("=" * 72)

    # --------------------------------------------------------
    # 保存混淆矩阵
    # --------------------------------------------------------
    plot_confusion_matrix(
        cm,
        CLASS_NAMES,
        png_path=(
            "confusion_matrix_06439.png"
        ),
        pdf_path=(
            "confusion_matrix_06439.pdf"
        ),
    )


if __name__ == "__main__":
    evaluate_model()