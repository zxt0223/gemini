import torch
import torchaudio
import librosa
from torchaudio import transforms as T
from torch.utils.data import Dataset
import pandas as pd
import math
import os
import json
import torch.nn.functional as F

class SPRSoundDataset(Dataset):
    def __init__(self, data_path, split='train', target_sr=16000, fixed_seconds=8):
        self.data_path = data_path
        self.split = split
        self.target_sr = target_sr
        self.target_samples = target_sr * fixed_seconds
        
        self.label_map = {
            'Normal': 0, 'Fine Crackle': 1, 'Coarse Crackle': 1,
            'Wheeze': 2, 'Rhonchi': 2, 'Stridor': 2, 'Wheeze+Crackle': 3,
        }
        self.samples = self._load_metadata()
        print(f"📦 SPRSound [{split}] 集加载完毕，共找到 {len(self.samples)} 个有效音频样本。")

    def _load_metadata(self):
        samples = []
        wav_dir = os.path.join(self.data_path, f'{self.split}2022_wav')
        json_dir = os.path.join(self.data_path, f'{self.split}2022_json')
            
        json_path_map = {}
        for root, _, files in os.walk(json_dir):
            for f in files:
                if f.endswith('.json'):
                    json_path_map[f] = os.path.join(root, f)

        for root, _, files in os.walk(wav_dir):
            for file in files:
                if file.endswith('.wav'):
                    wav_path = os.path.join(root, file)
                    json_filename = file.replace('.wav', '.json')
                    
                    if json_filename in json_path_map:
                        json_path = json_path_map[json_filename]
                        with open(json_path, 'r', encoding='utf-8') as f:
                            info = json.load(f)
                            
                        raw_label = info.get('record_annotation', info.get('recording_annotation', 'Normal'))
                        if raw_label == 'Poor Quality' or not raw_label: continue  
                            
                        if raw_label == 'Normal': mapped_label = 0
                        elif raw_label == 'DAS': mapped_label = 1
                        elif raw_label == 'CAS': mapped_label = 2
                        elif 'DAS' in raw_label and 'CAS' in raw_label: mapped_label = 3
                        else: continue
                            
                        samples.append({'wav_path': wav_path, 'label': mapped_label, 'file_id': file})
        return samples

    def __getitem__(self, idx):
        sample = self.samples[idx]
        waveform, sr = torchaudio.load(sample['wav_path'])
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=self.target_sr)
            
        current_samples = waveform.shape[1]
        if current_samples > self.target_samples:
            waveform = waveform[:, :self.target_samples]
        elif current_samples < self.target_samples:
            pad_len = self.target_samples - current_samples
            waveform = F.pad(waveform, (0, pad_len))
            
        return waveform, torch.tensor(sample['label'], dtype=torch.long), sample['file_id']

    def __len__(self): return len(self.samples)


class ICBHIDataset(Dataset):
    def __init__(self, data_path, split, metadatafile='metadata.csv', duration=8, 
                 samplerate=16000, fade_samples_ratio=16, 
                 pad_type="circular", meta_label="", transform=None):
        self.data_path = data_path
        self.csv_path = metadatafile if os.path.isabs(metadatafile) else os.path.join(self.data_path, metadatafile)
        self.split = split
        self.meta_label = meta_label
        self.duration = duration
        self.samplerate = samplerate
        self.targetsample = duration * samplerate
        self.pad_type = pad_type
        self.transform = transform 
        
        self.df = pd.read_csv(self.csv_path)
        if self.split in ['train', 'test']:
            self.df = self.df[(self.df["split"] == self.split)]
            
        self.fade_samples = int(self.samplerate / fade_samples_ratio)
        self.fade = T.Fade(fade_in_len=self.fade_samples, fade_out_len=self.fade_samples, fade_shape='linear')
        self.fade_out = T.Fade(fade_in_len=0, fade_out_len=self.fade_samples, fade_shape='linear')

        # 🌟 修改 1：更改后缀名，强制系统生成一个包含真实设备标签的新缓存文件！
        suffix = f"_duration{self.duration}_AdversarialDevice"
        self.pth_path = os.path.join(self.data_path, f"icbhi-4{self.split}{suffix}.pth")

        if os.path.exists(self.pth_path):
            pth_dataset = torch.load(self.pth_path)
            self.data, self.labels, self.metadata_labels = pth_dataset['data'], pth_dataset['label'], pth_dataset['meta_label']
            print(f"📦 已加载对抗训练专用缓存: {self.pth_path}")
        else:
            self.data, self.labels, self.metadata_labels = self.get_dataset()
            torch.save({"data": self.data, "label": self.labels, "meta_label": self.metadata_labels}, self.pth_path)

    def get_sample(self, i):
        ith_row = self.df.iloc[i]
        filepath = os.path.join(self.data_path, ith_row['filepath'])
        onset, offset = ith_row['onset'], ith_row['offset']
        
        label = 0
        if ith_row['wheezes']: label = 3 if ith_row['crackles'] else 2
        elif ith_row['crackles']: label = 1

        # 🌟 修改 2：直接从 ICBHI 的标准文件名中硬提取设备标签
        device_label = 0
        if 'AKGC417L' in filepath: device_label = 0
        elif 'LittC2SE' in filepath or 'Litt3200' in filepath: device_label = 1
        elif 'Meditron' in filepath: device_label = 2
        elif 'WelchAllyn' in filepath: device_label = 3

        sr = librosa.get_samplerate(filepath)
        audio, _ = torchaudio.load(filepath, frame_offset=int(onset*sr), num_frames=int((offset-onset)*sr))
        
        if audio.shape[0] > 1: audio = torch.mean(audio, dim=0, keepdim=True)
        if sr != self.samplerate: audio = T.Resample(orig_freq=sr, new_freq=self.samplerate)(audio)
        
        # 返回音频，病理标签，设备标签
        return self.fade(audio), label, device_label
    def get_dataset(self):
        dataset, labels, meta_labels = [], [], []
        for i in range(len(self.df)):
            audio, label, meta = self.get_sample(i)   
            if audio.shape[-1] > self.targetsample:
                audio = audio[..., :self.targetsample]
            else:
                if self.pad_type == 'circular':
                    audio = audio.repeat(1, math.ceil(self.targetsample / audio.shape[-1]))[..., :self.targetsample]
                    audio = self.fade_out(audio)
                else:
                    tmp = torch.zeros(1, self.targetsample)
                    tmp[..., :audio.shape[-1]] = audio
                    audio = tmp
            dataset.append(audio)
            labels.append(label)
            meta_labels.append(meta)
        return torch.unsqueeze(torch.vstack(dataset), 1), torch.tensor(labels, dtype=torch.long), torch.tensor(meta_labels, dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        audio = self.data[idx]
        if self.transform: audio = self.transform(audio)
        return audio, self.labels[idx], self.metadata_labels[idx]
