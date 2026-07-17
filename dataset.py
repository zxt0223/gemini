import math
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset


DEVICE_MAP: Dict[str, int] = {
    "AKGC417L": 0,
    "LittC2SE": 1,
    "Litt3200": 1,
    "Meditron": 2,
    "WelchAllyn": 3,
}

CLASS_NAMES = ["Normal", "Crackle", "Wheeze", "Both"]


def _safe_torch_load(path: str):
    """兼容 PyTorch 2.6 的 weights_only 默认值变化。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class ICBHIDataset(Dataset):
    """
    ICBHI 呼吸周期数据集。

    主要改动：
    1. 缓存原始呼吸周期，而不是缓存已经重复填充的 8 秒波形。
    2. 训练阶段可随机裁剪/随机重复相位，验证阶段完全确定。
    3. 设备标签直接读取 metadata.csv 的 device 列。
    4. 返回 patient id，便于患者级划分和泄漏检查。

    返回：
        waveform: [1, target_samples]
        class_label: int64
        device_label: int64，未知设备为 -1
        sample_id: 文件名与周期位置组成的字符串
    """

    CACHE_VERSION = "rawcycle_v3"

    def __init__(
        self,
        data_path: str,
        split: Optional[str],
        metadatafile: str,
        duration: float = 8.0,
        samplerate: int = 16000,
        training: bool = False,
        cache: bool = True,
        indices: Optional[Sequence[int]] = None,
        random_gain: bool = False,
    ) -> None:
        super().__init__()
        self.data_path = data_path
        self.csv_path = (
            metadatafile
            if os.path.isabs(metadatafile)
            else os.path.join(data_path, metadatafile)
        )
        self.split = split
        self.duration = float(duration)
        self.samplerate = int(samplerate)
        self.target_samples = int(round(self.duration * self.samplerate))
        self.training = bool(training)
        self.random_gain = bool(random_gain)

        df = pd.read_csv(self.csv_path)
        df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()

        required = {
            "patient",
            "filepath",
            "onset",
            "offset",
            "crackles",
            "wheezes",
            "split",
            "device",
        }
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"metadata.csv 缺少字段: {sorted(missing)}")

        if split is not None:
            df = df[df["split"].astype(str) == str(split)].copy()

        df.reset_index(drop=True, inplace=True)
        if indices is not None:
            df = df.iloc[list(indices)].reset_index(drop=True)

        self.df = df

        split_tag = "all" if split is None else str(split)
        cache_name = (
            f"icbhi_{split_tag}_sr{self.samplerate}_{self.CACHE_VERSION}.pth"
        )
        self.cache_path = os.path.join(self.data_path, cache_name)

        if cache and indices is None and os.path.isfile(self.cache_path):
            payload = _safe_torch_load(self.cache_path)
            self.cycles = payload["cycles"]
            self.labels = payload["labels"].long()
            self.device_labels = payload["device_labels"].long()
            self.patient_ids = [str(x) for x in payload["patient_ids"]]
            self.sample_ids = list(payload["sample_ids"])
            print(f"📦 已加载原始周期缓存: {self.cache_path}")
        else:
            (
                self.cycles,
                self.labels,
                self.device_labels,
                self.patient_ids,
                self.sample_ids,
            ) = self._build_dataset()

            if cache and indices is None:
                torch.save(
                    {
                        "cycles": self.cycles,
                        "labels": self.labels,
                        "device_labels": self.device_labels,
                        "patient_ids": self.patient_ids,
                        "sample_ids": self.sample_ids,
                    },
                    self.cache_path,
                )
                print(f"💾 已生成原始周期缓存: {self.cache_path}")

        if indices is not None and cache:
            # indices 通常通过单独实例化完整数据集后在外部做 Subset；这里仅作保护。
            print("ℹ️ indices 模式不写入共享缓存。")

        print(
            f"📦 ICBHI [{split_tag}] | samples={len(self.labels)} | "
            f"training={self.training}"
        )

    @staticmethod
    def _row_to_class_label(row: pd.Series) -> int:
        crackle = int(row["crackles"]) == 1
        wheeze = int(row["wheezes"]) == 1
        if crackle and wheeze:
            return 3
        if crackle:
            return 1
        if wheeze:
            return 2
        return 0

    def _resolve_audio_path(self, filepath: str) -> str:
        path = filepath if os.path.isabs(filepath) else os.path.join(self.data_path, filepath)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"找不到音频文件: {path}")
        return path

    def _load_cycle(self, row: pd.Series) -> torch.Tensor:
        filepath = self._resolve_audio_path(str(row["filepath"]))
        waveform, sr = torchaudio.load(filepath)

        if waveform.ndim != 2 or waveform.size(-1) == 0:
            raise RuntimeError(f"无效音频: {filepath}, shape={tuple(waveform.shape)}")

        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        onset = max(0.0, float(row["onset"]))
        offset = max(onset, float(row["offset"]))
        start = min(int(round(onset * sr)), waveform.size(-1))
        end = min(int(round(offset * sr)), waveform.size(-1))

        cycle = waveform[:, start:end]
        if cycle.size(-1) == 0:
            cycle = torch.zeros(1, max(1, int(0.05 * sr)), dtype=waveform.dtype)

        if sr != self.samplerate:
            cycle = torchaudio.functional.resample(
                cycle,
                orig_freq=sr,
                new_freq=self.samplerate,
            )

        # 去直流，降低设备基线差异。
        cycle = cycle - cycle.mean(dim=-1, keepdim=True)
        peak = cycle.abs().amax().clamp_min(1e-6)
        cycle = (cycle / peak).float().contiguous()
        return cycle

    def _build_dataset(
        self,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, List[str], List[str]]:
        cycles: List[torch.Tensor] = []
        labels: List[int] = []
        devices: List[int] = []
        patients: List[str] = []
        sample_ids: List[str] = []

        for _, row in self.df.iterrows():
            cycle = self._load_cycle(row)
            label = self._row_to_class_label(row)
            device = DEVICE_MAP.get(str(row["device"]), -1)
            patient = str(row["patient"])
            sample_id = (
                f"{row['filepath']}|{float(row['onset']):.3f}-{float(row['offset']):.3f}"
            )

            cycles.append(cycle)
            labels.append(label)
            devices.append(device)
            patients.append(patient)
            sample_ids.append(sample_id)

        return (
            cycles,
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(devices, dtype=torch.long),
            patients,
            sample_ids,
        )

    def _fix_length(self, waveform: torch.Tensor, training: Optional[bool] = None) -> torch.Tensor:
        is_training = self.training if training is None else bool(training)
        length = waveform.size(-1)

        if length >= self.target_samples:
            if is_training and length > self.target_samples:
                start = random.randint(0, length - self.target_samples)
            else:
                start = max(0, (length - self.target_samples) // 2)
            return waveform[:, start : start + self.target_samples]

        # 短周期采用重复填充，但训练时随机化重复相位，减少固定拼接位置。
        repeat_count = math.ceil((self.target_samples + length) / length)
        tiled = waveform.repeat(1, repeat_count)

        if is_training:
            start = random.randint(0, max(0, length - 1))
        else:
            start = 0

        fixed = tiled[:, start : start + self.target_samples].clone()

        # 对最终 10 ms 做淡出，避免硬截断；不在每个重复接缝处制造额外包络。
        fade_len = min(int(0.01 * self.samplerate), fixed.size(-1) // 4)
        if fade_len > 1:
            fade = torch.linspace(1.0, 0.0, fade_len, dtype=fixed.dtype)
            fixed[:, -fade_len:] *= fade

        return fixed

    def __len__(self) -> int:
        return int(self.labels.numel())

    def get_item(self, idx: int, training: Optional[bool] = None):
        is_training = self.training if training is None else bool(training)
        waveform = self._fix_length(self.cycles[idx], training=is_training)

        if is_training and self.random_gain:
            gain = 10.0 ** random.uniform(-3.0, 3.0) / 20.0
            waveform = (waveform * gain).clamp(-1.0, 1.0)

        return (
            waveform,
            self.labels[idx],
            self.device_labels[idx],
            self.sample_ids[idx],
        )

    def __getitem__(self, idx: int):
        return self.get_item(idx, training=self.training)


class ICBHIView(Dataset):
    """同一份缓存数据的训练/验证视图，避免重复加载大缓存。"""

    def __init__(self, base: ICBHIDataset, indices: Sequence[int], training: bool):
        self.base = base
        self.indices = list(map(int, indices))
        self.training = bool(training)
        self.labels = base.labels[self.indices]
        self.device_labels = base.device_labels[self.indices]
        self.patient_ids = [base.patient_ids[i] for i in self.indices]
        self.sample_ids = [base.sample_ids[i] for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base.get_item(self.indices[idx], training=self.training)


class SPRSoundDataset(Dataset):
    """保留原项目兼容性的 SPRSound 数据集。"""

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        target_sr: int = 16000,
        fixed_seconds: int = 8,
    ) -> None:
        self.data_path = data_path
        self.split = split
        self.target_sr = target_sr
        self.target_samples = target_sr * fixed_seconds
        self.samples = self._load_metadata()
        print(f"📦 SPRSound [{split}] 共 {len(self.samples)} 个样本")

    def _load_metadata(self):
        import json

        samples = []
        wav_dir = os.path.join(self.data_path, f"{self.split}2022_wav")
        json_dir = os.path.join(self.data_path, f"{self.split}2022_json")

        json_path_map = {}
        for root, _, files in os.walk(json_dir):
            for filename in files:
                if filename.endswith(".json"):
                    json_path_map[filename] = os.path.join(root, filename)

        for root, _, files in os.walk(wav_dir):
            for filename in files:
                if not filename.endswith(".wav"):
                    continue
                json_path = json_path_map.get(filename.replace(".wav", ".json"))
                if json_path is None:
                    continue
                with open(json_path, "r", encoding="utf-8") as handle:
                    info = json.load(handle)
                raw = info.get(
                    "record_annotation",
                    info.get("recording_annotation", "Normal"),
                )
                if not raw or raw == "Poor Quality":
                    continue
                if raw == "Normal":
                    label = 0
                elif raw == "DAS":
                    label = 1
                elif raw == "CAS":
                    label = 2
                elif "DAS" in raw and "CAS" in raw:
                    label = 3
                else:
                    continue
                samples.append(
                    {
                        "wav_path": os.path.join(root, filename),
                        "label": label,
                        "file_id": filename,
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        waveform, sr = torchaudio.load(sample["wav_path"])
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

        if waveform.size(-1) > self.target_samples:
            waveform = waveform[:, : self.target_samples]
        else:
            waveform = F.pad(waveform, (0, self.target_samples - waveform.size(-1)))

        return waveform, torch.tensor(sample["label"]), sample["file_id"]
