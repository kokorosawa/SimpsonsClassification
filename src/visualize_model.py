import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from model import SimpsonsClassifier


def visualize_filters_and_features(model, input_image, device):
    """視覺化 CNN 的 filters 和 feature maps"""

    model.eval()

    # ===== 1. 提取 filter 權重 =====
    def visualize_filters(layer, layer_name):
        """畫出卷積層的 filter 權重"""
        filters = layer.weight.data.cpu().numpy()  # [out_channels, in_channels, H, W]
        num_filters = filters.shape[0]

        # 只顯示前 32 個 filters
        num_display = min(32, num_filters)
        fig, axes = plt.subplots(4, 8, figsize=(12, 8))
        fig.suptitle(f"{layer_name} - Filter Weights", fontsize=14)

        for i in range(num_display):
            ax = axes[i // 8, i % 8]
            # 取第一個 in_channel 的 filter
            filter_img = filters[i, 0, :, :]
            ax.imshow(filter_img, cmap="gray")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(f"../result/{layer_name}_filters.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"✅ {layer_name} filters 已保存")

    # ===== 2. 提取 feature maps =====
    def visualize_features(layer, input_tensor, layer_name):
        """畫出卷積層的 feature map"""
        output = layer(input_tensor)  # [batch, channels, H, W]
        features = output.data.cpu().numpy()[0]  # 取第一張圖的 features

        num_features = features.shape[0]
        num_display = min(32, num_features)

        fig, axes = plt.subplots(4, 8, figsize=(12, 8))
        fig.suptitle(f"{layer_name} - Feature Maps", fontsize=14)

        for i in range(num_display):
            ax = axes[i // 8, i % 8]
            feature = features[i, :, :]
            ax.imshow(feature, cmap="hot")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(
            f"../result/{layer_name}_features.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"✅ {layer_name} features 已保存")

        return output

    # ===== 3. 執行前向傳播並提取中間層 =====
    input_image = input_image.to(device)

    # 假設模型結構有 conv1, conv2 等層
    counter = 0
    with torch.no_grad():
        # 第一層卷積
        if hasattr(model, "model"):
            backbone = model.model
            # 對於 MaxVit，需要找到卷積層
            for name, layer in backbone.named_modules():
                if isinstance(layer, nn.Conv2d):
                    print(f"找到卷積層: {name}")
                    visualize_filters(layer, f"conv_{name}")
                    input_image = visualize_features(layer, input_image, f"conv_{name}")
                else:
                    continue
                counter += 1
                if counter >= 4:  # 只視覺化前 4 層
                    break

        # 完整前向傳播
        output = model(input_image)

    return output


# ===== 使用範例 =====
if __name__ == "__main__":
    from transforms import test_transform
    from PIL import Image
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = "4"

    # 載入模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpsonsClassifier(
        num_classes=50, path_pretrained_weights="../models/simpsons_classifier_best.pth"
    ).to(device)

    # 載入測試圖片
    img = Image.open("../data/train/homer_simpson/ENQ_16pic_0006.jpg")
    input_tensor = test_transform(img).unsqueeze(0)  # [1, 3, 224, 224]

    # 視覺化
    visualize_filters_and_features(model, input_tensor, device)
