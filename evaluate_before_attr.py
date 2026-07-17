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

from dataset import CLASS_NAMES, ICBHIDataset
from model import InnovativeResNet
from train import (
    Config,
    MelFrontend,
    calc_icbhi_score,
    fused_probabilities,
    seed_everything,
    seed_worker,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="评估病理属性解耦与组合一致性 ICBHI 模型"
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="一个或多个 best_checkpoint.pth；多个时概率融合",
    )
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-shift", type=int, default=4)
    parser.add_argument("--output-dir", default="evaluation_attr")
    return parser.parse_args()


def safe_torch_load(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def config_from_checkpoint(payload: Dict) -> Config:
    cfg = Config()
    stored = payload.get("config", {})
    valid_names = {field.name for field in fields(Config)}
    for name, value in stored.items():
        if name in valid_names:
            setattr(cfg, name, value)
    return cfg


def load_models(paths: Sequence[str], device: torch.device):
    models: List[InnovativeResNet] = []
    reference_cfg = None
    frontend_keys = [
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
        "temporal_dim",
        "attribute_fusion_weight",
    ]

    for path in paths:
        payload = safe_torch_load(path, device)
        cfg = config_from_checkpoint(payload)

        if reference_cfg is None:
            reference_cfg = cfg
        else:
            for key in frontend_keys:
                if getattr(cfg, key) != getattr(reference_cfg, key):
                    raise ValueError(
                        f"融合 checkpoint 配置不一致: {path} 的 {key}="
                        f"{getattr(cfg, key)}，期望 {getattr(reference_cfg, key)}"
                    )

        model = InnovativeResNet(
            num_classes=4,
            feature_dim=cfg.feature_dim,
            temporal_dim=cfg.temporal_dim,
        ).to(device)
        state = (
            payload.get("selected_state_dict")
            or payload.get("ema_state_dict")
            or payload.get("model_state_dict")
            or payload
        )
        cleaned = {
            str(key).removeprefix("module."): value
            for key, value in state.items()
        }
        model.load_state_dict(cleaned, strict=True)
        model.eval()
        models.append(model)
        print(
            f"✅ 已加载: {path} | source={payload.get('selected_source', 'unknown')}"
        )

    if reference_cfg is None:
        raise RuntimeError("没有加载任何 checkpoint。")
    return models, reference_cfg


def safe_time_shift(spec: torch.Tensor, shift_frames: int) -> torch.Tensor:
    if shift_frames == 0:
        return spec
    time_length = spec.size(-1)
    floor = spec.amin(dim=(-2, -1), keepdim=True)
    if abs(shift_frames) >= time_length:
        return floor.expand_as(spec).clone()

    shifted = floor.expand_as(spec).clone()
    if shift_frames > 0:
        shifted[..., shift_frames:] = spec[..., :-shift_frames]
    else:
        shift = -shift_frames
        shifted[..., :-shift] = spec[..., shift:]
    return shifted


def model_probabilities(
    model: InnovativeResNet,
    spec: torch.Tensor,
    fusion_weight: float,
) -> torch.Tensor:
    class_logits, attr_logits = model(spec, return_attributes=True)
    return fused_probabilities(class_logits, attr_logits, fusion_weight)


@torch.inference_mode()
def predict(
    models,
    frontend,
    loader,
    device,
    fusion_weight: float,
    tta: bool,
    shift_frames: int,
):
    labels_all: List[int] = []
    preds_original: List[int] = []
    preds_tta: List[int] = []

    for waveforms, labels, _, _ in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        spec = frontend(waveforms.float(), augment=False)

        original_probs = torch.zeros(
            waveforms.size(0),
            4,
            device=device,
            dtype=torch.float32,
        )
        tta_probs = torch.zeros_like(original_probs)

        for model in models:
            probs = model_probabilities(model, spec, fusion_weight)
            original_probs += probs

            if tta:
                left = model_probabilities(
                    model,
                    safe_time_shift(spec, -shift_frames),
                    fusion_weight,
                )
                right = model_probabilities(
                    model,
                    safe_time_shift(spec, shift_frames),
                    fusion_weight,
                )
                tta_probs += 0.60 * probs + 0.20 * left + 0.20 * right

        original_probs /= len(models)
        preds_original.extend(original_probs.argmax(dim=1).cpu().tolist())

        if tta:
            tta_probs /= len(models)
            preds_tta.extend(tta_probs.argmax(dim=1).cpu().tolist())

        labels_all.extend(labels.tolist())

    return labels_all, preds_original, preds_tta


def save_confusion_matrix(cm: np.ndarray, path: Path, title: str) -> None:
    row_sum = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(
        cm,
        row_sum,
        out=np.zeros_like(cm, dtype=float),
        where=row_sum != 0,
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(normalized, vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, label="Row-normalized proportion")
    ax.set_xticks(range(4), CLASS_NAMES)
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for row in range(4):
        for col in range(4):
            ax.text(
                col,
                row,
                f"{normalized[row, col]:.1%}\n({cm[row, col]})",
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def report(name: str, labels, preds, output_dir: Path):
    score, se, sp, cm, recalls = calc_icbhi_score(labels, preds)
    print("\n" + "=" * 72)
    print(name)
    print(f"ICBHI Score : {score:.4f}")
    print(f"Sensitivity : {se:.4f}")
    print(f"Specificity : {sp:.4f}")
    print("Confusion matrix:")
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

    safe_name = name.lower().replace(" ", "_")
    save_confusion_matrix(cm, output_dir / f"{safe_name}.png", name)
    return {
        "name": name,
        "score": float(score),
        "sensitivity": float(se),
        "specificity": float(sp),
        "confusion_matrix": cm.tolist(),
        "class_recall": {
            class_name: float(value)
            for class_name, value in zip(CLASS_NAMES, recalls)
        },
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cfg = load_models(args.checkpoints, device)
    seed_everything(cfg.seed)

    frontend = MelFrontend(cfg).to(device).eval()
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
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    labels, original_preds, tta_preds = predict(
        models,
        frontend,
        loader,
        device,
        fusion_weight=cfg.attribute_fusion_weight,
        tta=args.tta,
        shift_frames=args.tta_shift,
    )

    results = [
        report(
            "Attribute-consistency original or ensemble",
            labels,
            original_preds,
            output_dir,
        )
    ]
    if args.tta:
        results.append(
            report(
                "Attribute-consistency conservative TTA",
                labels,
                tta_preds,
                output_dir,
            )
        )

    (output_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"✅ 指标与混淆矩阵已保存到: {output_dir}")


if __name__ == "__main__":
    main()