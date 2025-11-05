# 🎬 Simpson 角色分類專案

## 📌 專案簡介

這是一個基於深度學習的**角色識別系統**，使用先進的視覺 Transformer 模型（MaxVit、Swin Transformer 等）自動識別美國卡通劇集《辛普森一家》中的 **50 個角色**。


## 🚀 快速開始

### 1️⃣ 安裝環境
```bash
conda create -n SimpsonsClassification python=3.10
conda activate SimpsonsClassification
pip install -r requirements.txt
```

### 2️⃣ 訓練模型
```bash
cd src
python train.py
```

### 3️⃣ 測試與評估
```bash
python eval.py
```

### 4️⃣ 可視化結果
```bash
python visualize_model.py      # 查看模型架構與特徵
python visualize_transforms.py # 查看數據增強效果
```

## 📁 項目結構

```
SimpsonsClassification/
├── data/train/              # 50 個角色的訓練圖片
├── models/                  # 預訓練與保存的模型
├── result/                  # 預測結果與分析圖表
├── src/
│   ├── train.py            # 訓練主程序
│   ├── eval.py             # 評估與測試
│   ├── model.py            # 模型定義
│   ├── dataset.py          # 數據加載
│   ├── transforms.py       # 數據增強
│   └── visualize_*.py      # 可視化工具
└── test-renamed_images/     # 測試集圖片
```

## 🔧 主要技術

- **框架**：PyTorch
- **骨幹網絡**：MaxVit
- **優化器**：Adam + StepLR 調度
- **損失函數**：CrossEntropyLoss
- **評估方法**：Accuracy、Precision、Recall、F1-Score、混淆矩陣

## 模型架構
MaxVit Transformer 作為骨幹網絡，並在分類頭部添加了 LayerNorm 和 Dropout 層以提升泛化能力。
```
self.model = models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1)
in_features = self.model.classifier[-1].in_features
self.model.classifier[-1] = nn.Sequential(
    nn.LayerNorm(in_features),
    nn.Dropout(0.2),
    nn.Linear(in_features, num_classes),
)
```

## 使用的增強策略

- 🔄 **幾何變換**：旋轉、透視、仿射變換
- 🎨 **顏色調整**：色調、對比度、飽和度抖動
- 📊 **噪聲添加**：高斯、泊松、加鹽噪聲
- 🌫️ **模糊銳化**：高斯模糊、隨機銳化
- 🎭 **背景疊加**：隨機背景覆蓋
![Transform Visualization](result/transform_visualization.png)



## 📈 訓練配置

```python
# 超參數
batch_size = 16
learning_rate = 1e-4
num_epochs = 100
optimizer = Adam
scheduler = StepLR(step_size=10, gamma=0.1)
early_stopping_patience = 10

# 數據分割
train_split = 80%
val_split = 20%
```

## 🎯 混淆矩陣分析

混淆矩陣用於深入分析模型在各個角色上的表現，展示預測結果與真實標籤的對應關係。

### 混淆矩陣可視化

![Confusion Matrix](result/confusion_matrix.png)

### 解讀指南

| 元素 | 含義 | 最佳情況 |
|------|------|---------|
| **對角線元素** | 正確分類的樣本數 | ✅ 越大越好（黃色） |
| **非對角線元素** | 誤分類的樣本數 | ✅ 越小越好（深紫色） |
| **行 (實際類別)** | 真實標籤的分佈 | 應均勻分佈 |
| **列 (預測類別)** | 模型預測的傾向 | 應與行對齐 |

## 🔬 模型可視化結果

### 2. 卷積層濾波器權重

![Conv Stem Filters](result/conv_stem.0.0_filters.png)

卷積層學習到的特徵濾波器，展示：
- 邊界檢測器
- 顏色識別器
- 紋理分析器

### 3. 特徵圖激活狀態

![Conv Stem Features](result/conv_stem.0.0_features.png)

模型在不同層級激活的特徵圖，展示：
- 低層特徵：邊界、顏色
- 中層特徵：形狀、質地
- 高層特徵：語義信息

