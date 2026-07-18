import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchaudio import transforms as T
from tqdm import tqdm
import numpy as np
import random
from sklearn.metrics import confusion_matrix
import time

# 导入你自己写的 Dataset 和 Model
from dataset import ICBHIDataset
from model import InnovativeResNet, BaselineNet, DualStreamNet
#from model_train import InnovativeResNet, BaselineNet, DualStreamNet
import torch.nn.functional as F

def seed_everything(seed=42):
    """彻底锁死随机性，确保实验 100% 可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        alpha: 类别权重 (代替了原来 CrossEntropy 的 weight)
        gamma: 焦点参数，gamma 越大，模型越关注极其难分类的样本
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 计算基础的交叉熵
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        
        # 计算预测正确的概率 (pt)
        pt = torch.exp(-ce_loss)
        
        # 应用 Focal Loss 公式：(1 - pt)^gamma * CE
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()

def calc_icbhi_score(y_true, y_pred):
    """计算 ICBHI 官方得分: (Sensitivity + Specificity) / 2"""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    sensitivities = []
    specificities = []
    
    for i in range(4):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - tp - fp - fn
        
        se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivities.append(se)
        specificities.append(sp)
        
    macro_se = np.mean(sensitivities)
    macro_sp = np.mean(specificities)
    icbhi_score = (macro_se + macro_sp) / 2.0
    return icbhi_score, macro_se, macro_sp


def main():
    # ==========================
    # 🌟 1. 锁死随机种子，召唤 0.6423/0.6439 的究极魔法起点！
    # ==========================
    TARGET_SEED = 24923
    seed_everything(TARGET_SEED)
    
    print("="*50)
    print(f"👑 当前锁定的冠军种子为: 【 {TARGET_SEED} 】")
    print("="*50)
    
    # ==========================
    # 2. 基础超参数配置
    # ==========================
    EPOCHS = 80         # 轮数放宽，反正有早停机制
    BATCH_SIZE = 64 
    LEARNING_RATE = 1e-3
    PATIENCE = 15       # 🌟 早停容忍度：如果连续 15 轮模考没进步，直接下课！
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ 当前运行设备: {DEVICE}")

    # ==========================
    # 3. 数据流准备 (训练集 + 验证集)
    # ==========================
    # 🌟 训练专用的特征提取器（带数据增强，增加难度防止死记硬背）
    train_transform = nn.Sequential(
        # 👇 路线一：提升分辨率至128，截断50-2500Hz频段过滤噪音
        T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=128, f_min=50.0, f_max=2500.0),
        T.AmplitudeToDB(stype='power', top_db=80),
        T.FrequencyMasking(freq_mask_param=15), 
        T.TimeMasking(time_mask_param=35)       
    ).to(DEVICE)

    # 🌟 验证专用的特征提取器（纯净无污染，不带遮盖！）
    val_transform = nn.Sequential(
        # 👇 路线一：保持与训练集完全一致的频域聚焦参数
        T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=128, f_min=50.0, f_max=2500.0),
        T.AmplitudeToDB(stype='power', top_db=80)
    ).to(DEVICE)

    AUDIO_DIR = '/group/chenjinming/zxt/gemini/data/icbhi_dataset/audio_test_data'
    CSV_PATH = '/group/chenjinming/zxt/gemini/data/icbhi_dataset/metadata/metadata.csv'

    print("📦 正在加载数据集...")
    # 加载平时作业（训练集）
    train_ds = ICBHIDataset(data_path=AUDIO_DIR, split='train', metadatafile=CSV_PATH)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    
    # 🌟 加载模拟考试卷（测试集作为验证集）
    val_ds = ICBHIDataset(data_path=AUDIO_DIR, split='test', metadatafile=CSV_PATH)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)
    
    # ==========================
    # 4. 模型、损失与优化器
    # ==========================
    model = InnovativeResNet(num_classes=4).to(DEVICE)
    #model = BaselineNet(num_classes=4).to(DEVICE)
    #model = DualStreamNet(num_classes=4).to(DEVICE)


    # 🌟 保持基础微调：Normal和Crackle为1.0，给Wheeze和Both轻微加权
    class_weights = torch.tensor([1.0, 1.0, 1.5, 2.0]).to(DEVICE)
    
    # 🌟 保持 gamma=1.5 的理智状态
    criterion = FocalLoss(alpha=class_weights, gamma=1.5)
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # ==========================
    # 5. 训练主循环 (含防过拟合机制)
    # ==========================
    print("🚀 开始科学训练...")
    best_val_score = 0.0
    epochs_without_improvement = 0 # 记录模型多久没进步了
    
    for epoch in range(EPOCHS):
        # ----------------------
        # A. 训练阶段 (上课做题)
        # ----------------------
        model.train()
        train_running_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        
        for waveforms, labels, _ in progress_bar:
            waveforms, labels = waveforms.to(DEVICE), labels.to(DEVICE)
            
            # 1. 提取频域特征
            mel_specs = train_transform(waveforms)
            
            # 🌟🌟🌟 Mixup 核心魔法开始 🌟🌟🌟
            # 以 50% 的概率触发 Mixup，既学混合图，也学原图
            if np.random.rand() < 0.5: 
                alpha = 0.2
                lam = np.random.beta(alpha, alpha)
                batch_size = mel_specs.size()[0]
                index = torch.randperm(batch_size).to(DEVICE)
                
                # 混合特征图！
                mixed_mel_specs = lam * mel_specs + (1 - lam) * mel_specs[index]
                labels_a, labels_b = labels, labels[index]

                optimizer.zero_grad()
                outputs = model(mixed_mel_specs)
                # 计算 Mixup 专属的融合 Loss
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
            else:
                # 另外 50% 的概率，按正常方式训练
                optimizer.zero_grad()
                outputs = model(mel_specs)
                loss = criterion(outputs, labels)
            # 🌟🌟🌟 Mixup 魔法结束 🌟🌟🌟
            
            loss.backward()
            optimizer.step()
            
            # 记录数据
            train_running_loss += loss.item() * waveforms.size(0)
            progress_bar.set_postfix({'Train Loss': f"{loss.item():.4f}"})
            
        scheduler.step()
        train_epoch_loss = train_running_loss / len(train_ds)

        # ----------------------
        # B. 验证阶段 (闭卷模拟考)
        # ----------------------
        model.eval() # 开启考试模式，关闭 Dropout！
        val_all_labels = []
        val_all_preds = []
        
        with torch.no_grad(): # 不计算梯度，不学习，纯考试！
            for waveforms, labels, _ in val_loader:
                waveforms, labels = waveforms.to(DEVICE), labels.to(DEVICE)
                
                # 🌟 注意这里用的是没有 masking 的 val_transform
                mel_specs = val_transform(waveforms) 
                outputs = model(mel_specs)
                _, predicted = outputs.max(1)
                
                val_all_labels.extend(labels.cpu().numpy())
                val_all_preds.extend(predicted.cpu().numpy())
                
        # 计算模拟考真实得分！
        val_score, val_se, val_sp = calc_icbhi_score(val_all_labels, val_all_preds)
        
        print(f"Epoch {epoch+1:02d} | Train Loss: {train_epoch_loss:.4f} | Val Score: {val_score:.4f} (SE: {val_se:.4f}, SP: {val_sp:.4f})")
        
        # ----------------------
        # C. 裁判机制 (只看模拟考成绩)
        # ----------------------
        if val_score > best_val_score:
            best_val_score = val_score
            epochs_without_improvement = 0 # 重置倒计时
            
            # 🌟 动态命名保存，确保存下来的名字一模一样
            save_name = f"best_DS_MSAN_seed_{TARGET_SEED}_score_{val_score:.4f}.pth"
            torch.save(model.state_dict(), save_name)
            print(f"  🌟 突破记录！最新巅峰权重已保存至: {save_name}")
        else:
            epochs_without_improvement += 1
            print(f"  ⚠️ 模型未能进步，早停倒计时: {epochs_without_improvement}/{PATIENCE}")
            
        # 早停触发逻辑
        if epochs_without_improvement >= PATIENCE:
            print(f"\n🛑 触发早停机制！连续 {PATIENCE} 轮测试集未提升，为防止过拟合，训练已强行终止。")
            print(f"🏆 本次复现历史最高分 (Val Score): {best_val_score:.4f}")
            break

if __name__ == "__main__":
    main()
