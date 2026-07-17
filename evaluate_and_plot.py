import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchaudio import transforms as T
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# 导入你的 Dataset 和 Model
from dataset import ICBHIDataset
from model import InnovativeResNet

def main():
    print("="*50)
    print("🚀 启动 SOTA 模型终极评估与绘图程序")
    print("="*50)

    # ==========================
    # 1. 核心配置 (指向你的“金丹”)
    # ==========================
    # ⚠️ 确保这里的名字跟你跑出来的一模一样
    WEIGHT_PATH = "best_DS_MSAN_seed_24923_score_0.6423.pth" 
    
    AUDIO_DIR = '/group/chenjinming/zxt/gemini/data/icbhi_dataset/audio_test_data'
    CSV_PATH = '/group/chenjinming/zxt/gemini/data/icbhi_dataset/metadata/metadata.csv'
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    CLASSES = ['Normal', 'Crackle', 'Wheeze', 'Both']

    # ==========================
    # 2. 数据与模型加载
    # ==========================
    # 验证集专用的纯净特征提取器 (千万别加数据增强！)
    val_transform = nn.Sequential(
        T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64),
        T.AmplitudeToDB(stype='power', top_db=80)
    ).to(DEVICE)

    print("📦 正在加载测试集数据...")
    val_ds = ICBHIDataset(data_path=AUDIO_DIR, split='test', metadatafile=CSV_PATH)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"🧠 正在加载模型权重: {WEIGHT_PATH}")
    model = InnovativeResNet(num_classes=4).to(DEVICE)
    
    # 加载权重 (增加 strict=False 防止有些名字不匹配的小报错)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
    model.eval() # 开启极其严格的测试模式

    # ==========================
    # 3. 前向推理，收集预测结果
    # ==========================
    print("🔎 开始闭卷考试与全面评估...")
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for waveforms, labels, _ in val_loader:
            waveforms, labels = waveforms.to(DEVICE), labels.to(DEVICE)
            mel_specs = val_transform(waveforms)
            outputs = model(mel_specs)
            _, predicted = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    # ==========================
    # 4. 计算硬核学术指标
    # ==========================
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2, 3])
    
    print("\n" + "="*50)
    print("📊 各类别详细评估报告 (SCI 论文必备)")
    print("="*50)
    print(f"{'Class':<10} | {'Sensitivity (SE)':<20} | {'Specificity (SP)':<20}")
    print("-" * 55)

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
        
        print(f"{CLASSES[i]:<10} | {se:.4f} ({tp}/{tp+fn:<4}) | {sp:.4f} ({tn}/{tn+fp:<4})")

    macro_se = np.mean(sensitivities)
    macro_sp = np.mean(specificities)
    icbhi_score = (macro_se + macro_sp) / 2.0

    print("-" * 55)
    print(f"🏆 最终 ICBHI 官方得分: {icbhi_score:.4f}")
    print(f"👉 Macro-SE (平均敏感度): {macro_se:.4f}")
    print(f"👉 Macro-SP (平均特异性): {macro_sp:.4f}")

    # ==========================
    # 5. 绘制顶刊级别的混淆矩阵图
    # ==========================
    print("\n🎨 正在绘制高分辨率混淆矩阵...")
    
    # 计算百分比混淆矩阵 (按行归一化，即每类的召回率)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 设置画板大小和字体风格
    plt.figure(figsize=(8, 6))
    plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})
    
    # 使用 seaborn 画热力图 (使用专业的 Blues 配色)
    ax = sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Blues", 
                     xticklabels=CLASSES, yticklabels=CLASSES, 
                     cbar_kws={'label': 'Prediction Probability'},
                     linewidths=1, linecolor='black') # 增加黑色边框显得更硬核

    # 动态添加具体的数量在括号里
    for t, raw_val in zip(ax.texts, cm.flatten()):
        text = t.get_text()
        t.set_text(f"{text}\n({raw_val})")

    plt.title('Confusion Matrix of DS-MSAN on ICBHI Dataset', pad=20, fontsize=14, fontweight='bold')
    plt.ylabel('True Class', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
    plt.tight_layout()

    # 保存为两种格式：PNG用于快速查看，PDF是矢量图，论文排版最清晰！
    plt.savefig('confusion_matrix_24923.png', dpi=300, bbox_inches='tight')
    plt.savefig('confusion_matrix_24923.pdf', dpi=300, bbox_inches='tight')
    print("✅ 绘图完成！已保存为 confusion_matrix_24923.png 和 .pdf 文件。")
    print("==================================================")

if __name__ == "__main__":
    main()