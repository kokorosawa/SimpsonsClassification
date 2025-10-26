import matplotlib.pyplot as plt
import os
from dataset import SimpsonsDataset, SimpsonsTestDataset
from train import Trainer
from torchvision import transforms
from model import SimpsonsClassifier
from torch.utils.data import DataLoader, random_split
import torch
from torch import nn, optim
from transforms import transform, test_transform, MultiAugmentWithOriginal
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_system")


def visualize_transforms():
    """顯示 transform 前後的圖片"""
    multi_transform = MultiAugmentWithOriginal(transform, num_augments=10)
    dataset = SimpsonsDataset(transform=multi_transform)

    # 取第一張圖片
    images, labels = dataset[0]

    # images 是 5D 張量: (num_augments, C, H, W)
    num_augments = images.shape[0]

    fig, axes = plt.subplots(1, num_augments, figsize=(20, 4))

    for i in range(num_augments):
        img = images[i].permute(1, 2, 0).numpy()  # (C, H, W) -> (H, W, C)
        # 正規化回 [0, 1]
        img = (img - img.min()) / (img.max() - img.min())

        axes[i].imshow(img)
        axes[i].set_title(f"Augment {i}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("../result/transform_visualization.png")


if __name__ == "__main__":
    visualize_transforms()
