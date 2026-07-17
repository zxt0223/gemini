import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from dataset import (
    CLASS_NAMES,
    ICBHIDataset,
)
from model import InnovativeResNet
from train import (
    Config,
    MelFrontend,
    calc_icbhi_score,
    labels_to_attributes,
    seed_everything,
    seed_worker,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "评估无 DANN、"
            "属性辅助监督版 ICBHI 模型"
        )
    )

    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help=(
            "一个或多个 best_checkpoint.pth；"
            "多个时对四分类概率平均"
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--tta",
        action="store_true",
    )

    parser.add_argument(
        "--tta-shift",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--output-dir",
        default="evaluation_attr_aux",
    )

    return parser.parse_args()


def safe_torch_load(
    path: str,
    device: torch.device,
):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def config_from_checkpoint(
    payload: Dict,
) -> Config:
    cfg = Config()

    stored = payload.get(
        "config",
        {},
    )

    valid_names = {
        field.name
        for field in fields(Config)
    }

    for name, value in stored.items():
        if name in valid_names:
            setattr(
                cfg,
                name,
                value,
            )

    return cfg


def load_models(
    paths: Sequence[str],
    device: torch.device,
):
    models: List[
        InnovativeResNet
    ] = []

    reference_cfg = None

    compatibility_keys = [
        "sample_rate",
        "duration",
        "n_fft",
        "win_length",
        "hop_length",
        "n_mels",
        "f_min",
        "f_max",
        "top_db",
        "feature_dim",
    ]

    for path in paths:
        payload = safe_torch_load(
            path,
            device,
        )

        cfg = config_from_checkpoint(
            payload
        )

        if reference_cfg is None:
            reference_cfg = cfg

        else:
            for key in compatibility_keys:
                if (
                    getattr(cfg, key)
                    != getattr(
                        reference_cfg,
                        key,
                    )
                ):
                    raise ValueError(
                        "融合 checkpoint "
                        f"配置不一致: {path} "
                        f"的 {key}="
                        f"{getattr(cfg, key)}，"
                        "期望 "
                        f"{getattr(reference_cfg, key)}"
                    )

        model = InnovativeResNet(
            num_classes=4,
            feature_dim=cfg.feature_dim,
        ).to(device)

        state = (
            payload.get(
                "selected_state_dict"
            )
            or payload.get(
                "ema_state_dict"
            )
            or payload.get(
                "model_state_dict"
            )
            or payload
        )

        cleaned = {
            str(key).removeprefix(
                "module."
            ): value
            for key, value
            in state.items()
        }

        model.load_state_dict(
            cleaned,
            strict=True,
        )

        model.eval()
        models.append(model)

        print(
            f"✅ 已加载: {path} | "
            f"source="
            f"{payload.get('selected_source', 'unknown')}"
        )

    if reference_cfg is None:
        raise RuntimeError(
            "没有加载任何 checkpoint。"
        )

    return (
        models,
        reference_cfg,
    )


def safe_time_shift(
    spec: torch.Tensor,
    shift_frames: int,
) -> torch.Tensor:
    if shift_frames == 0:
        return spec

    time_length = spec.size(-1)

    floor = spec.amin(
        dim=(-2, -1),
        keepdim=True,
    )

    if (
        abs(shift_frames)
        >= time_length
    ):
        return (
            floor.expand_as(spec)
            .clone()
        )

    shifted = (
        floor.expand_as(spec)
        .clone()
    )

    if shift_frames > 0:
        shifted[
            ...,
            shift_frames:
        ] = spec[
            ...,
            :-shift_frames
        ]

    else:
        shift = -shift_frames

        shifted[
            ...,
            :-shift
        ] = spec[
            ...,
            shift:
        ]

    return shifted


@torch.inference_mode()
def model_outputs(
    model: InnovativeResNet,
    spec: torch.Tensor,
):
    (
        class_logits,
        attr_logits,
    ) = model(
        spec,
        return_attributes=True,
    )

    class_probs = F.softmax(
        class_logits.float(),
        dim=1,
    )

    attr_probs = torch.sigmoid(
        attr_logits.float()
    )

    return (
        class_probs,
        attr_probs,
    )


@torch.inference_mode()
def predict(
    models,
    frontend,
    loader,
    device,
    tta: bool,
    shift_frames: int,
):
    labels_all: List[int] = []
    preds_original: List[int] = []
    preds_tta: List[int] = []

    attr_targets_all = []
    attr_probs_all = []

    for (
        waveforms,
        labels,
        _,
        _,
    ) in loader:
        waveforms = waveforms.to(
            device,
            non_blocking=True,
        )

        spec = frontend(
            waveforms.float(),
            augment=False,
        )

        original_probs = torch.zeros(
            waveforms.size(0),
            4,
            device=device,
            dtype=torch.float32,
        )

        original_attr_probs = (
            torch.zeros(
                waveforms.size(0),
                2,
                device=device,
                dtype=torch.float32,
            )
        )

        tta_probs = torch.zeros_like(
            original_probs
        )

        for model in models:
            (
                class_probs,
                attr_probs,
            ) = model_outputs(
                model,
                spec,
            )

            original_probs += (
                class_probs
            )

            original_attr_probs += (
                attr_probs
            )

            if tta:
                (
                    left_probs,
                    _,
                ) = model_outputs(
                    model,
                    safe_time_shift(
                        spec,
                        -shift_frames,
                    ),
                )

                (
                    right_probs,
                    _,
                ) = model_outputs(
                    model,
                    safe_time_shift(
                        spec,
                        shift_frames,
                    ),
                )

                tta_probs += (
                    0.60 * class_probs
                    + 0.20 * left_probs
                    + 0.20 * right_probs
                )

        original_probs /= len(
            models
        )

        original_attr_probs /= len(
            models
        )

        preds_original.extend(
            original_probs.argmax(
                dim=1
            ).cpu().tolist()
        )

        if tta:
            tta_probs /= len(models)

            preds_tta.extend(
                tta_probs.argmax(
                    dim=1
                ).cpu().tolist()
            )

        labels_all.extend(
            labels.tolist()
        )

        attr_targets_all.append(
            labels_to_attributes(
                labels
            ).long()
        )

        attr_probs_all.append(
            original_attr_probs.cpu()
        )

    return (
        labels_all,
        preds_original,
        preds_tta,
        torch.cat(
            attr_targets_all,
            dim=0,
        ),
        torch.cat(
            attr_probs_all,
            dim=0,
        ),
    )


def save_confusion_matrix(
    cm: np.ndarray,
    path: Path,
    title: str,
) -> None:
    row_sum = cm.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        cm,
        row_sum,
        out=np.zeros_like(
            cm,
            dtype=float,
        ),
        where=row_sum != 0,
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    image = ax.imshow(
        normalized,
        vmin=0.0,
        vmax=1.0,
    )

    fig.colorbar(
        image,
        ax=ax,
        label=(
            "Row-normalized proportion"
        ),
    )

    ax.set_xticks(
        range(4),
        CLASS_NAMES,
    )

    ax.set_yticks(
        range(4),
        CLASS_NAMES,
    )

    ax.set_xlabel(
        "Predicted class"
    )

    ax.set_ylabel(
        "True class"
    )

    ax.set_title(title)

    for row in range(4):
        for col in range(4):
            ax.text(
                col,
                row,
                (
                    f"{normalized[row, col]:.1%}"
                    f"\n({cm[row, col]})"
                ),
                ha="center",
                va="center",
            )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def report(
    name: str,
    labels,
    preds,
    output_dir: Path,
):
    (
        score,
        se,
        sp,
        cm,
        recalls,
    ) = calc_icbhi_score(
        labels,
        preds,
    )

    print(
        "\n" + "=" * 72
    )

    print(name)

    print(
        f"ICBHI Score : "
        f"{score:.4f}"
    )

    print(
        f"Sensitivity : "
        f"{se:.4f}"
    )

    print(
        f"Specificity : "
        f"{sp:.4f}"
    )

    print(
        "Confusion matrix:"
    )

    print(cm)

    print(
        classification_report(
            labels,
            preds,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    safe_name = (
        name.lower()
        .replace(" ", "_")
    )

    save_confusion_matrix(
        cm,
        output_dir
        / f"{safe_name}.png",
        name,
    )

    return {
        "name": name,

        "score": float(score),

        "sensitivity": float(se),

        "specificity": float(sp),

        "confusion_matrix": (
            cm.tolist()
        ),

        "class_recall": {
            class_name: float(value)
            for class_name, value
            in zip(
                CLASS_NAMES,
                recalls,
            )
        },
    }


def attribute_report(
    targets: torch.Tensor,
    probabilities: torch.Tensor,
):
    predictions = (
        probabilities >= 0.5
    ).long()

    names = [
        "Crackle-present",
        "Wheeze-present",
    ]

    result = {}

    print(
        "\nAttribute auxiliary-head report "
        "(not used for final class decision)"
    )

    for index, name in enumerate(
        names
    ):
        target = targets[:, index]
        prediction = (
            predictions[:, index]
        )

        tp = int(
            (
                (target == 1)
                & (prediction == 1)
            ).sum()
        )

        fn = int(
            (
                (target == 1)
                & (prediction == 0)
            ).sum()
        )

        tn = int(
            (
                (target == 0)
                & (prediction == 0)
            ).sum()
        )

        fp = int(
            (
                (target == 0)
                & (prediction == 1)
            ).sum()
        )

        if tp + fn:
            recall = (
                tp / (tp + fn)
            )
        else:
            recall = 0.0

        if tn + fp:
            specificity = (
                tn / (tn + fp)
            )
        else:
            specificity = 0.0

        accuracy = (
            (tp + tn)
            / max(
                1,
                tp + tn + fp + fn,
            )
        )

        print(
            f"{name}: "
            f"Recall={recall:.4f}, "
            f"Specificity={specificity:.4f}, "
            f"Accuracy={accuracy:.4f}"
        )

        result[name] = {
            "recall": float(recall),

            "specificity": float(
                specificity
            ),

            "accuracy": float(
                accuracy
            ),

            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
        }

    return result


def main():
    args = parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    (
        models,
        cfg,
    ) = load_models(
        args.checkpoints,
        device,
    )

    seed_everything(
        cfg.seed
    )

    frontend = MelFrontend(
        cfg
    ).to(device).eval()

    test_dataset = ICBHIDataset(
        data_path=cfg.audio_dir,
        split="test",
        metadatafile=cfg.csv_path,
        duration=cfg.duration,
        samplerate=cfg.sample_rate,
        training=False,
        cache=True,
    )

    loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            args.num_workers > 0
        ),
        worker_init_fn=seed_worker,
        generator=(
            torch.Generator()
            .manual_seed(
                cfg.seed
            )
        ),
    )

    (
        labels,
        original_preds,
        tta_preds,
        attr_targets,
        attr_probs,
    ) = predict(
        models,
        frontend,
        loader,
        device,
        tta=args.tta,
        shift_frames=args.tta_shift,
    )

    results = [
        report(
            (
                "Attribute-auxiliary "
                "original or ensemble"
            ),
            labels,
            original_preds,
            output_dir,
        )
    ]

    if args.tta:
        results.append(
            report(
                (
                    "Attribute-auxiliary "
                    "conservative TTA"
                ),
                labels,
                tta_preds,
                output_dir,
            )
        )

    attrs = attribute_report(
        attr_targets,
        attr_probs,
    )

    payload = {
        "classification_results": (
            results
        ),

        "attribute_auxiliary_results": (
            attrs
        ),

        "decision_rule": (
            "four-class head only; "
            "attribute head not fused"
        ),
    }

    (
        output_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "✅ 指标与混淆矩阵"
        f"已保存到: {output_dir}"
    )


if __name__ == "__main__":
    main()