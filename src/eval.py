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
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

torch.multiprocessing.set_sharing_strategy("file_system")


def generate_confusion_matrix(dataset, predictions, true_labels):
    """生成混淆矩陣"""
    pred_labels = [p for p in predictions]  # 提取預測值

    cm = confusion_matrix(
        true_labels, pred_labels, labels=list(dataset.class_to_idx.values())
    )
    fig, ax = plt.subplots(figsize=(24, 20))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=list(dataset.class_to_idx.keys())
    )
    disp.plot(ax=ax, cmap="viridis", values_format="d")

    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.savefig("../result/confusion_matrix.png")
    plt.close()


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"

    dataset = SimpsonsDataset(transform=transform)
    classes = dataset.class_to_idx
    train_dataset, val_dataset = random_split(
        dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))]
    )
    test_dataset = SimpsonsTestDataset(transform=test_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=64
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=64)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=64)

    model = SimpsonsClassifier(
        num_classes=len(dataset.classes),
        path_pretrained_weights="../models/simpsons_classifier_best.pth",
    )
    model = model.cuda()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(
        model,
        classes=classes,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )
    preds, labels = trainer.confusion_matrix()
    print("preds:", len(preds))
    print("labels:", len(labels))
    generate_confusion_matrix(dataset, preds, labels)


if __name__ == "__main__":
    main()
