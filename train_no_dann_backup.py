import argparse
import copy
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchaudio import transforms as T
from tqdm import tqdm

from dataset import CLASS_NAMES, ICBHIDataset, ICBHIView
from model import InnovativeResNet


@dataclass
class Config:
    audio_dir: str = (
        "/group/chenjinming/zxt/gemini/data/icbhi_dataset/audio_test_data"
    )
    csv_path: str = (
        "/group/chenjinming/zxt/gemini/data/icbhi_dataset/metadata/metadata.csv"
    )
    output_dir: str = "runs/icbhi_residual_dann"

    seed: int = 24923
    epochs: int = 80
    batch_size: int = 48
    num_workers: int = 8
    patience: int = 18

    sample_rate: int = 16000
    duration: float = 8.0
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 512
    n_mels: int = 128
    f_min: float = 50.0
    f_max: float = 2500.0
    top_db: float = 80.0

    # 降低 OneCycleLR 的峰值学习率，减少梯度溢出。
    learning_rate: float = 5e-4
    weight_decay: float = 1e-2
    grad_clip: float = 2.0

    val_ratio: float = 0.20
    focal_gamma: float = 1.5

    mixup_probability: float = 0.35
    mixup_alpha: float = 0.25

    # 降低设备对抗分支强度。
    device_loss_weight: float = 0.03
    use_device_adversarial: bool = True
    grl_max: float = 0.5

    use_ema: bool = True
    ema_decay: float = 0.995

    freq_mask_param: int = 12
    time_mask_param: int = 24

    noise_probability: float = 0.30
    max_noise_snr_db: float = 30.0
    min_noise_snr_db: float = 18.0

    use_amp: bool = True

    # False：保持当前 metadata.csv 中的 train/test 划分。
    # True：从训练候选集中移除所有也出现在 official test 的患者。
    strict_official_test_patient_disjoint: bool = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="训练稳定版 ICBHI 模型"
    )

    parser.add_argument("--seed", type=int, default=24923)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--output-dir", default=None)

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device-loss-weight", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)

    parser.add_argument(
        "--disable-amp",
        action="store_true",
        help="关闭自动混合精度，速度较慢但数值最稳定",
    )

    parser.add_argument(
        "--strict-patient-disjoint",
        action="store_true",
        help="移除 official train 中所有也出现在 official test 的患者",
    )

    return parser.parse_args()


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=device)


class FocalLoss(nn.Module):
    """多分类 Focal Loss，alpha 不参与 pt 的计算。"""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        reduction: str = "mean",
    ) -> None:
        super().__init__()

        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)

        target_log_probs = log_probs.gather(
            1,
            targets.unsqueeze(1),
        ).squeeze(1)

        pt = target_log_probs.exp()

        loss = (
            -((1.0 - pt).pow(self.gamma))
            * target_log_probs
        )

        if self.alpha is not None:
            loss = loss * self.alpha.gather(0, targets)

        if self.reduction == "sum":
            return loss.sum()

        if self.reduction == "none":
            return loss

        return loss.mean()


class MelFrontend(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()

        self.mel = T.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=2.0,
            center=True,
            pad_mode="reflect",
        )

        self.to_db = T.AmplitudeToDB(
            stype="power",
            top_db=cfg.top_db,
        )

        self.freq_mask = T.FrequencyMasking(
            cfg.freq_mask_param
        )

        self.time_mask = T.TimeMasking(
            cfg.time_mask_param
        )

    @staticmethod
    def normalize(spec: torch.Tensor) -> torch.Tensor:
        mean = spec.mean(
            dim=(-2, -1),
            keepdim=True,
        )

        std = spec.std(
            dim=(-2, -1),
            keepdim=True,
        ).clamp_min(1e-5)

        return (spec - mean) / std

    def linear_mel(
        self,
        waveforms: torch.Tensor,
    ) -> torch.Tensor:
        return self.mel(waveforms)

    def finish(
        self,
        linear_mel: torch.Tensor,
        augment: bool,
    ) -> torch.Tensor:
        spec = self.to_db(
            linear_mel.clamp_min(1e-10)
        )

        spec = self.normalize(spec)

        if augment:
            spec = self.freq_mask(spec)
            spec = self.time_mask(spec)

        return spec

    def forward(
        self,
        waveforms: torch.Tensor,
        augment: bool = False,
    ) -> torch.Tensor:
        # MelSpectrogram(power=2)、dB 转换和标准化强制 FP32。
        with torch.cuda.amp.autocast(enabled=False):
            linear_mel = self.linear_mel(
                waveforms.float()
            )

            return self.finish(
                linear_mel,
                augment=augment,
            )


class ModelEMA:
    """
    参数使用带 warm-up 的 EMA。

    BatchNorm 的 running_mean、running_var 和
    num_batches_tracked 每次从实时模型直接复制。
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.995,
    ) -> None:
        self.module = copy.deepcopy(model).eval()
        self.decay = float(decay)
        self.updates = 0

        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1

        warmup_decay = (
            (1.0 + self.updates)
            / (10.0 + self.updates)
        )

        decay = min(
            self.decay,
            warmup_decay,
        )

        source_parameters = dict(
            model.named_parameters()
        )

        for name, ema_parameter in (
            self.module.named_parameters()
        ):
            source = source_parameters[name].detach()

            ema_parameter.mul_(decay).add_(
                source,
                alpha=1.0 - decay,
            )

        source_buffers = dict(
            model.named_buffers()
        )

        for name, ema_buffer in (
            self.module.named_buffers()
        ):
            ema_buffer.copy_(
                source_buffers[name].detach()
            )


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)

    os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = (
        torch.initial_seed()
        % (2 ** 32)
    )

    random.seed(worker_seed)
    np.random.seed(worker_seed)


def calc_icbhi_score(
    y_true: Sequence[int],
    y_pred: Sequence[int],
):
    """
    SP = Normal 正确数 / Normal 总数
    SE = 三种异常类别正确数之和 / 异常样本总数
    Score = (SE + SP) / 2
    """
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
    )

    normal_total = cm[0].sum()
    abnormal_total = cm[1:].sum()

    sp = (
        float(cm[0, 0] / normal_total)
        if normal_total
        else 0.0
    )

    abnormal_correct = int(
        cm[1, 1]
        + cm[2, 2]
        + cm[3, 3]
    )

    se = (
        float(
            abnormal_correct
            / abnormal_total
        )
        if abnormal_total
        else 0.0
    )

    score = (se + sp) / 2.0

    recalls = []

    for idx in range(4):
        total = cm[idx].sum()

        recalls.append(
            float(cm[idx, idx] / total)
            if total
            else 0.0
        )

    return score, se, sp, cm, recalls


def print_metrics(
    prefix: str,
    score,
    se,
    sp,
    cm,
    recalls,
) -> None:
    recall_text = ", ".join(
        f"{name}={value:.4f}"
        for name, value in zip(
            CLASS_NAMES,
            recalls,
        )
    )

    print(
        f"{prefix} "
        f"Score={score:.4f} | "
        f"SE={se:.4f} | "
        f"SP={sp:.4f} | "
        f"Recall[{recall_text}]"
    )

    print(cm)


def metrics_to_dict(metrics) -> Dict:
    score, se, sp, cm, recalls = metrics

    return {
        "score": float(score),
        "sensitivity": float(se),
        "specificity": float(sp),
        "confusion_matrix": cm.tolist(),
        "class_recall": {
            name: float(value)
            for name, value in zip(
                CLASS_NAMES,
                recalls,
            )
        },
    }


def add_waveform_noise(
    waveforms: torch.Tensor,
    cfg: Config,
) -> torch.Tensor:
    batch = waveforms.size(0)

    gain_db = torch.empty(
        batch,
        1,
        1,
        device=waveforms.device,
    ).uniform_(-3.0, 3.0)

    output = (
        waveforms
        * torch.pow(
            10.0,
            gain_db / 20.0,
        )
    )

    apply_noise = (
        torch.rand(
            batch,
            1,
            1,
            device=waveforms.device,
        )
        < cfg.noise_probability
    )

    snr_db = torch.empty(
        batch,
        1,
        1,
        device=waveforms.device,
    ).uniform_(
        cfg.min_noise_snr_db,
        cfg.max_noise_snr_db,
    )

    signal_rms = (
        output.pow(2)
        .mean(
            dim=-1,
            keepdim=True,
        )
        .sqrt()
        .clamp_min(1e-5)
    )

    noise_rms = (
        signal_rms
        / torch.pow(
            10.0,
            snr_db / 20.0,
        )
    )

    noise = (
        torch.randn_like(output)
        * noise_rms
    )

    output = (
        output
        + noise * apply_noise
    )

    return output.clamp(
        -1.0,
        1.0,
    )


def make_patient_split(
    dataset: ICBHIDataset,
    test_dataset: ICBHIDataset,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    all_indices = np.arange(
        len(dataset)
    )

    candidate_indices = all_indices

    train_patients = set(
        dataset.patient_ids
    )

    test_patients = set(
        test_dataset.patient_ids
    )

    overlap = sorted(
        train_patients.intersection(
            test_patients
        )
    )

    if overlap:
        print(
            "⚠️ metadata 中 train/test "
            f"患者重叠: {overlap}"
        )

    if (
        cfg.strict_official_test_patient_disjoint
        and overlap
    ):
        overlap_set = set(overlap)

        candidate_indices = np.array(
            [
                i
                for i in all_indices
                if dataset.patient_ids[i]
                not in overlap_set
            ],
            dtype=np.int64,
        )

        print(
            "🔒 严格患者独立模式："
            "从开发集移除 "
            f"{len(all_indices) - len(candidate_indices)} "
            "个周期"
        )

    labels = (
        dataset.labels.numpy()[
            candidate_indices
        ]
    )

    groups = np.asarray(
        dataset.patient_ids,
        dtype=object,
    )[candidate_indices]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=cfg.val_ratio,
        random_state=cfg.seed,
    )

    train_pos, val_pos = next(
        splitter.split(
            candidate_indices,
            labels,
            groups,
        )
    )

    train_indices = (
        candidate_indices[train_pos]
    )

    val_indices = (
        candidate_indices[val_pos]
    )

    train_group_set = set(
        np.asarray(
            dataset.patient_ids
        )[train_indices]
    )

    val_group_set = set(
        np.asarray(
            dataset.patient_ids
        )[val_indices]
    )

    if train_group_set.intersection(
        val_group_set
    ):
        raise RuntimeError(
            "内部 train/validation "
            "患者发生重叠。"
        )

    return train_indices, val_indices


def make_sampler(
    labels: torch.Tensor,
    seed: int,
) -> WeightedRandomSampler:
    counts = torch.bincount(
        labels,
        minlength=4,
    ).float().clamp_min(1.0)

    # 使用平方根逆频率，避免 Both 类被过度采样。
    class_weights = counts.rsqrt()
    sample_weights = class_weights[labels]

    generator = (
        torch.Generator()
        .manual_seed(seed)
    )

    print(
        f"📊 训练类别数: "
        f"{counts.long().tolist()}"
    )

    print(
        "⚖️ 采样类别权重: "
        f"{[round(x, 6) for x in class_weights.tolist()]}"
    )

    return WeightedRandomSampler(
        weights=sample_weights.double(),
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


def make_loaders(cfg: Config):
    base_train = ICBHIDataset(
        data_path=cfg.audio_dir,
        split="train",
        metadatafile=cfg.csv_path,
        duration=cfg.duration,
        samplerate=cfg.sample_rate,
        training=False,
        cache=True,
    )

    test_dataset = ICBHIDataset(
        data_path=cfg.audio_dir,
        split="test",
        metadatafile=cfg.csv_path,
        duration=cfg.duration,
        samplerate=cfg.sample_rate,
        training=False,
        cache=True,
    )

    train_indices, val_indices = (
        make_patient_split(
            base_train,
            test_dataset,
            cfg,
        )
    )

    train_dataset = ICBHIView(
        base_train,
        train_indices,
        training=True,
    )

    val_dataset = ICBHIView(
        base_train,
        val_indices,
        training=False,
    )

    train_sampler = make_sampler(
        train_dataset.labels,
        cfg.seed,
    )

    loader_kwargs = dict(
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(
            cfg.num_workers > 0
        ),
        worker_init_fn=seed_worker,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=train_sampler,
        drop_last=True,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        generator=(
            torch.Generator()
            .manual_seed(cfg.seed + 1)
        ),
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        generator=(
            torch.Generator()
            .manual_seed(cfg.seed + 2)
        ),
        **loader_kwargs,
    )

    print(
        "✅ 患者级内部划分: "
        f"train={len(train_dataset)}, "
        f"val={len(val_dataset)}, "
        f"official_test={len(test_dataset)}"
    )

    print(
        "👥 患者数: "
        f"train={len(set(train_dataset.patient_ids))}, "
        f"val={len(set(val_dataset.patient_ids))}, "
        f"test={len(set(test_dataset.patient_ids))}"
    )

    return (
        train_loader,
        val_loader,
        test_loader,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    frontend: MelFrontend,
    loader: DataLoader,
    device: torch.device,
):
    model.eval()
    frontend.eval()

    all_labels = []
    all_preds = []

    for waveforms, labels, _, _ in loader:
        waveforms = waveforms.to(
            device,
            non_blocking=True,
        )

        specs = frontend(
            waveforms.float(),
            augment=False,
        )

        logits = model(specs)

        preds = logits.argmax(
            dim=1
        )

        all_labels.extend(
            labels.numpy().tolist()
        )

        all_preds.extend(
            preds.cpu().numpy().tolist()
        )

    return calc_icbhi_score(
        all_labels,
        all_preds,
    )


def clone_state_dict(
    module: nn.Module,
) -> Dict[str, torch.Tensor]:
    return {
        name: tensor.detach()
        .cpu()
        .clone()
        for name, tensor
        in module.state_dict().items()
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    ema: Optional[ModelEMA],
    optimizer: optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    best_score: float,
    cfg: Config,
    raw_metrics: Dict,
    ema_metrics: Optional[Dict],
    selected_source: str,
    selected_state_dict: Dict[
        str,
        torch.Tensor,
    ],
    skipped_batches_total: int,
) -> None:
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": (
                model.state_dict()
            ),
            "ema_state_dict": (
                ema.module.state_dict()
                if ema is not None
                else None
            ),
            "selected_source": (
                selected_source
            ),
            "selected_state_dict": (
                selected_state_dict
            ),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "scheduler_state_dict": (
                scheduler.state_dict()
            ),
            "scaler_state_dict": (
                scaler.state_dict()
            ),
            "best_score": float(
                best_score
            ),
            "config": asdict(cfg),
            "raw_metrics": raw_metrics,
            "ema_metrics": ema_metrics,
            "skipped_batches_total": int(
                skipped_batches_total
            ),
            "class_names": CLASS_NAMES,
        },
        path,
    )


def lower_amp_scale(
    scaler: torch.cuda.amp.GradScaler,
) -> None:
    if not scaler.is_enabled():
        return

    current_scale = float(
        scaler.get_scale()
    )

    new_scale = max(
        current_scale / 2.0,
        1.0,
    )

    scaler.update(
        new_scale=new_scale
    )


def main() -> None:
    args = parse_args()

    cfg = Config(
        seed=args.seed
    )

    if args.audio_dir is not None:
        cfg.audio_dir = args.audio_dir

    if args.csv_path is not None:
        cfg.csv_path = args.csv_path

    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    if args.epochs is not None:
        cfg.epochs = args.epochs

    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    if args.num_workers is not None:
        cfg.num_workers = args.num_workers

    if args.learning_rate is not None:
        cfg.learning_rate = (
            args.learning_rate
        )

    if args.device_loss_weight is not None:
        cfg.device_loss_weight = (
            args.device_loss_weight
        )

    if args.grad_clip is not None:
        cfg.grad_clip = args.grad_clip

    if args.disable_amp:
        cfg.use_amp = False

    if args.strict_patient_disjoint:
        cfg.strict_official_test_patient_disjoint = True

    seed_everything(cfg.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    amp_enabled = bool(
        cfg.use_amp
        and device.type == "cuda"
    )

    output_dir = (
        Path(cfg.output_dir)
        / f"seed_{cfg.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        output_dir
        / "config.json"
    ).write_text(
        json.dumps(
            asdict(cfg),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 70)

    print(
        f"Seed={cfg.seed} | "
        f"Device={device} | "
        f"AMP={amp_enabled} | "
        f"Output={output_dir}"
    )

    print(
        f"lr={cfg.learning_rate:.2e} | "
        f"grad_clip={cfg.grad_clip:.2f} | "
        f"device_loss_weight="
        f"{cfg.device_loss_weight:.3f} | "
        f"grl_max={cfg.grl_max:.2f}"
    )

    print("=" * 70)

    (
        train_loader,
        val_loader,
        test_loader,
    ) = make_loaders(cfg)

    model = InnovativeResNet(
        num_classes=4,
        num_devices=4,
    ).to(device)

    frontend = MelFrontend(
        cfg
    ).to(device)

    criterion = FocalLoss(
        alpha=None,
        gamma=cfg.focal_gamma,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    scheduler = (
        optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            epochs=cfg.epochs,
            steps_per_epoch=len(
                train_loader
            ),
            pct_start=0.10,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )
    )

    scaler = (
        torch.cuda.amp.GradScaler(
            enabled=amp_enabled
        )
    )

    ema = (
        ModelEMA(
            model,
            cfg.ema_decay,
        )
        if cfg.use_ema
        else None
    )

    beta_dist = (
        torch.distributions.Beta(
            cfg.mixup_alpha,
            cfg.mixup_alpha,
        )
    )

    best_val_score = -1.0
    best_epoch = 0
    no_improvement = 0

    skipped_batches_total = 0

    best_path = (
        output_dir
        / "best_checkpoint.pth"
    )

    last_path = (
        output_dir
        / "last_checkpoint.pth"
    )

    for epoch in range(cfg.epochs):
        model.train()
        frontend.train()

        running_loss = 0.0
        running_class_loss = 0.0
        running_device_loss = 0.0

        seen = 0
        skipped_this_epoch = 0

        progress = tqdm(
            train_loader,
            desc=(
                f"Epoch {epoch + 1:02d}/"
                f"{cfg.epochs} [Train]"
            ),
            leave=False,
        )

        for step, batch in enumerate(
            progress
        ):
            (
                waveforms,
                labels,
                device_labels,
                _,
            ) = batch

            waveforms = waveforms.to(
                device,
                non_blocking=True,
            )

            labels = labels.to(
                device,
                non_blocking=True,
            )

            device_labels = (
                device_labels.to(
                    device,
                    non_blocking=True,
                )
            )

            waveforms = add_waveform_noise(
                waveforms,
                cfg,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            global_progress = (
                epoch * len(train_loader)
                + step
            ) / max(
                1,
                cfg.epochs
                * len(train_loader)
                - 1,
            )

            grl_schedule = (
                2.0
                / (
                    1.0
                    + math.exp(
                        -10.0
                        * global_progress
                    )
                )
                - 1.0
            )

            grl_lambda = (
                cfg.grl_max
                * grl_schedule
            )

            use_mixup = (
                torch.rand(
                    (),
                    device=device,
                ).item()
                < cfg.mixup_probability
            )

            # Mel 前端始终使用 FP32。
            with torch.cuda.amp.autocast(
                enabled=False
            ):
                linear_mel = (
                    frontend.linear_mel(
                        waveforms.float()
                    )
                )

                if not torch.isfinite(
                    linear_mel
                ).all():
                    skipped_this_epoch += 1
                    skipped_batches_total += 1

                    print(
                        "\n⚠️ 非有限 Mel 特征，"
                        "跳过 batch: "
                        f"epoch={epoch + 1}, "
                        f"step={step + 1}"
                    )

                    lower_amp_scale(scaler)
                    continue

                if use_mixup:
                    lam = (
                        beta_dist.sample()
                        .to(
                            device=device,
                            dtype=linear_mel.dtype,
                        )
                    )

                    index = torch.randperm(
                        linear_mel.size(0),
                        device=device,
                    )

                    linear_input = (
                        lam * linear_mel
                        + (1.0 - lam)
                        * linear_mel[index]
                    )
                else:
                    lam = None
                    index = None
                    linear_input = linear_mel

                specs = frontend.finish(
                    linear_input,
                    augment=True,
                )

                if not torch.isfinite(
                    specs
                ).all():
                    skipped_this_epoch += 1
                    skipped_batches_total += 1

                    print(
                        "\n⚠️ 非有限 dB Mel 特征，"
                        "跳过 batch: "
                        f"epoch={epoch + 1}, "
                        f"step={step + 1}"
                    )

                    lower_amp_scale(scaler)
                    continue

            # 只有 CNN 前向和损失计算使用 AMP。
            with torch.cuda.amp.autocast(
                enabled=amp_enabled
            ):
                if use_mixup:
                    logits = model(specs)

                    class_loss = (
                        lam
                        * criterion(
                            logits,
                            labels,
                        )
                        + (1.0 - lam)
                        * criterion(
                            logits,
                            labels[index],
                        )
                    )

                    device_loss = torch.zeros(
                        (),
                        device=device,
                    )

                else:
                    if (
                        cfg.use_device_adversarial
                    ):
                        (
                            logits,
                            device_logits,
                        ) = model(
                            specs,
                            grl_lambda=grl_lambda,
                            return_device=True,
                        )

                        valid_device = (
                            device_labels >= 0
                        )

                        if valid_device.any():
                            device_loss = (
                                F.cross_entropy(
                                    device_logits[
                                        valid_device
                                    ],
                                    device_labels[
                                        valid_device
                                    ],
                                )
                            )
                        else:
                            device_loss = (
                                torch.zeros(
                                    (),
                                    device=device,
                                )
                            )
                    else:
                        logits = model(specs)

                        device_loss = (
                            torch.zeros(
                                (),
                                device=device,
                            )
                        )

                    class_loss = criterion(
                        logits,
                        labels,
                    )

                loss = (
                    class_loss
                    + cfg.device_loss_weight
                    * device_loss
                )

            if not torch.isfinite(loss):
                skipped_this_epoch += 1
                skipped_batches_total += 1

                print(
                    "\n⚠️ 非有限 loss，"
                    "跳过 batch: "
                    f"epoch={epoch + 1}, "
                    f"step={step + 1}, "
                    f"cls={float(class_loss.detach().float()):.6f}, "
                    f"dev={float(device_loss.detach().float()):.6f}"
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                lower_amp_scale(scaler)
                continue

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            grad_norm = (
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=cfg.grad_clip,
                )
            )

            if not torch.isfinite(
                grad_norm
            ):
                skipped_this_epoch += 1
                skipped_batches_total += 1

                print(
                    "\n⚠️ 非有限梯度，"
                    "跳过 batch: "
                    f"epoch={epoch + 1}, "
                    f"step={step + 1}, "
                    f"loss={float(loss.detach().float()):.6f}, "
                    f"amp_scale={float(scaler.get_scale()):.1f}"
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                lower_amp_scale(scaler)
                continue

            scale_before = float(
                scaler.get_scale()
            )

            scaler.step(optimizer)
            scaler.update()

            scale_after = float(
                scaler.get_scale()
            )

            optimizer_updated = (
                scale_after
                >= scale_before
            )

            if not optimizer_updated:
                skipped_this_epoch += 1
                skipped_batches_total += 1

                optimizer.zero_grad(
                    set_to_none=True
                )

                print(
                    "\n⚠️ AMP 检测到溢出，"
                    "本 batch 未更新参数: "
                    f"epoch={epoch + 1}, "
                    f"step={step + 1}, "
                    f"scale={scale_before:.1f}"
                    f"->{scale_after:.1f}"
                )

                continue

            scheduler.step()

            if ema is not None:
                ema.update(model)

            batch_size = labels.size(0)

            seen += batch_size

            running_loss += (
                float(
                    loss.detach().float()
                )
                * batch_size
            )

            running_class_loss += (
                float(
                    class_loss
                    .detach()
                    .float()
                )
                * batch_size
            )

            running_device_loss += (
                float(
                    device_loss
                    .detach()
                    .float()
                )
                * batch_size
            )

            progress.set_postfix(
                loss=(
                    f"{float(loss.detach().float()):.4f}"
                ),
                lr=(
                    f"{optimizer.param_groups[0]['lr']:.2e}"
                ),
                skip=skipped_this_epoch,
            )

        if seen == 0:
            raise RuntimeError(
                "当前 epoch 没有任何有效参数更新。"
                "请使用 --disable-amp，"
                "或进一步降低学习率。"
            )

        train_loss = (
            running_loss / seen
        )

        train_class_loss = (
            running_class_loss
            / seen
        )

        train_device_loss = (
            running_device_loss
            / seen
        )

        raw_metrics = evaluate(
            model,
            frontend,
            val_loader,
            device,
        )

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train={train_loss:.4f} "
            f"(cls={train_class_loss:.4f}, "
            f"dev={train_device_loss:.4f}) | "
            f"Skipped={skipped_this_epoch}"
        )

        print_metrics(
            "  Validation RAW |",
            *raw_metrics,
        )

        ema_metrics = None

        if ema is not None:
            ema_metrics = evaluate(
                ema.module,
                frontend,
                val_loader,
                device,
            )

            print_metrics(
                "  Validation EMA |",
                *ema_metrics,
            )

        raw_score = raw_metrics[0]

        ema_score = (
            ema_metrics[0]
            if ema_metrics is not None
            else -1.0
        )

        if (
            ema_metrics is not None
            and ema_score
            > raw_score + 1e-12
        ):
            selected_source = "EMA"
            selected_metrics = ema_metrics
            selected_module = ema.module
        else:
            selected_source = "RAW"
            selected_metrics = raw_metrics
            selected_module = model

        selected_score = float(
            selected_metrics[0]
        )

        selected_state_dict = (
            clone_state_dict(
                selected_module
            )
        )

        print(
            f"  ✅ 本轮选择: "
            f"{selected_source} "
            f"(Score={selected_score:.4f})"
        )

        raw_metrics_dict = (
            metrics_to_dict(
                raw_metrics
            )
        )

        ema_metrics_dict = (
            metrics_to_dict(
                ema_metrics
            )
            if ema_metrics is not None
            else None
        )

        save_checkpoint(
            path=last_path,
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch + 1,
            best_score=best_val_score,
            cfg=cfg,
            raw_metrics=raw_metrics_dict,
            ema_metrics=ema_metrics_dict,
            selected_source=selected_source,
            selected_state_dict=(
                selected_state_dict
            ),
            skipped_batches_total=(
                skipped_batches_total
            ),
        )

        if (
            selected_score
            > best_val_score + 1e-6
        ):
            best_val_score = (
                selected_score
            )

            best_epoch = epoch + 1
            no_improvement = 0

            save_checkpoint(
                path=best_path,
                model=model,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch + 1,
                best_score=best_val_score,
                cfg=cfg,
                raw_metrics=raw_metrics_dict,
                ema_metrics=ema_metrics_dict,
                selected_source=(
                    selected_source
                ),
                selected_state_dict=(
                    selected_state_dict
                ),
                skipped_batches_total=(
                    skipped_batches_total
                ),
            )

            print(
                "  🌟 保存最佳内部验证权重: "
                f"{best_path}"
            )

        else:
            no_improvement += 1

            print(
                f"  ⚠️ 未提升: "
                f"{no_improvement}/"
                f"{cfg.patience}"
            )

        if (
            no_improvement
            >= cfg.patience
        ):
            print(
                "🛑 触发早停："
                f"连续 {cfg.patience} "
                "轮未提升。"
            )
            break

    if not best_path.is_file():
        raise FileNotFoundError(
            "训练结束但未生成 "
            "best_checkpoint.pth。"
        )

    print(
        "\n🔍 训练配置全部冻结后，"
        "仅评估一次 official test..."
    )

    checkpoint = safe_torch_load(
        best_path,
        device,
    )

    best_state = checkpoint.get(
        "selected_state_dict"
    )

    if best_state is None:
        best_state = checkpoint.get(
            "ema_state_dict"
        )

        if best_state is None:
            best_state = checkpoint[
                "model_state_dict"
            ]

    selected_source = (
        checkpoint.get(
            "selected_source",
            "UNKNOWN",
        )
    )

    model.load_state_dict(
        best_state,
        strict=True,
    )

    model.to(device).eval()

    print(
        "📌 使用内部验证选中的"
        f"权重来源: {selected_source}"
    )

    test_metrics = evaluate(
        model,
        frontend,
        test_loader,
        device,
    )

    print_metrics(
        "Official Test |",
        *test_metrics,
    )

    (
        test_score,
        test_se,
        test_sp,
        test_cm,
        test_recalls,
    ) = test_metrics

    result = {
        "seed": cfg.seed,
        "best_epoch": int(
            checkpoint.get(
                "epoch",
                best_epoch,
            )
        ),
        "best_weight_source": (
            selected_source
        ),
        "best_internal_val_score": float(
            best_val_score
        ),
        "official_test_score": float(
            test_score
        ),
        "official_test_sensitivity": float(
            test_se
        ),
        "official_test_specificity": float(
            test_sp
        ),
        "official_test_confusion_matrix": (
            test_cm.tolist()
        ),
        "official_test_class_recall": {
            name: float(value)
            for name, value in zip(
                CLASS_NAMES,
                test_recalls,
            )
        },
        "skipped_batches_total": int(
            skipped_batches_total
        ),
        "config": asdict(cfg),
    }

    result_path = (
        output_dir
        / "final_result.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"✅ 结果已保存: "
        f"{result_path}"
    )


if __name__ == "__main__":
    main()