import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import SimpsonsDataset, SimpsonsTestDataset
from model import SimpsonsClassifier
from tqdm import tqdm
from transforms import MultiAugmentWithOriginal, transform, test_transform
import wandb
from torch.nn import functional as F


class Trainer:
    def __init__(
        self,
        model,
        classes,
        train_loader,
        val_loader,
        test_loader,
        criterion,
        optimizer,
        scheduler,
        device,
    ):
        self.model = model
        self.classes = classes
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def train(self, num_epochs, val_every_n_epochs=5, patience=10):
        self.model.to(self.device)
        best_val_loss = float("inf")
        epochs_without_improvement = 0

        for epoch in range(num_epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in tqdm(self.train_loader):
                if images.dim() == 5:
                    b, n, c, h, w = images.size()
                    images = images.view(b * n, c, h, w)
                    labels = labels.repeat_interleave(n)

                images, labels = images.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            epoch_loss = running_loss / len(self.train_loader.dataset)
            train_accuracy = 100 * correct / total
            current_lr = self.optimizer.param_groups[0]["lr"]

            if self.scheduler is not None:
                self.scheduler.step()

            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": epoch_loss,
                    "train_accuracy": train_accuracy,
                    "learning_rate": current_lr,
                }
            )
            if (epoch) % val_every_n_epochs == 0:
                val_loss, val_accuracy = self.validate()
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "val_loss": val_loss,
                        "val_accuracy": val_accuracy,
                    }
                )

                # Early stopping logic
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                    self.save_model(f"../models/simpsons_classifier_best.pth")
                    print(
                        f"✅ New best model saved with validation loss: {val_loss:.4f}"
                    )
                else:
                    epochs_without_improvement += val_every_n_epochs

                if epochs_without_improvement >= patience:
                    print(f"⚠️  Early stopping triggered after {epoch + 1} epochs")
                    print(f"Best validation loss: {best_val_loss:.4f}")
                    break

            print(
                f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Train Acc: {train_accuracy:.2f}%"
            )

            self.save_model(f"../models/maxvit_t_tta_{epoch+1}.pth")

    def validate(self):
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader):
                if images.dim() == 5:
                    b, n, c, h, w = images.size()
                    images = images.view(b * n, c, h, w)
                    labels = labels.repeat_interleave(n)

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss = running_loss / len(self.val_loader.dataset)
        val_accuracy = 100 * correct / total
        print(f"Validation Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}%")
        return val_loss, val_accuracy

    def test(self, use_tta=False, num_tta=5):
        self.model.eval()
        predictions = []
        f = open("../result/submission.csv", "w")
        f.write("id,character\n")
        with torch.no_grad():
            for images, img_ids in tqdm(self.test_loader):
                images = images.to(self.device)

                if use_tta:
                    probs_accum = torch.zeros(
                        images.size(0), len(self.classes), device=self.device
                    )
                    for _ in range(num_tta):
                        outputs = self.model(images)
                        probs_accum += F.softmax(outputs, dim=1)
                    probs_accum /= num_tta
                    _, predicted = torch.max(probs_accum, 1)
                else:
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs.data, 1)

                predictions.extend(zip(img_ids, predicted.cpu().numpy()))

        print(f"Total test samples: {len(predictions)}")
        predictions = sorted(predictions, key=lambda x: x[0])
        for img_id, pred in predictions:
            character_name = list(self.classes.keys())[pred]
            f.write(f"{img_id},{character_name}\n")
        f.close()
        return predictions

    def confusion_matrix(self):
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        preds = []
        labels_list = []
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader):
                if images.dim() == 5:
                    b, n, c, h, w = images.size()
                    images = images.view(b * n, c, h, w)
                    labels = labels.repeat_interleave(n)

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                preds.extend(predicted.cpu().numpy())
                labels_list.extend(labels.cpu().numpy())

        return preds, labels_list

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "4"

    wandb.init(project="SimpsonsClassification", name="maxvit_t_tta")

    multi_transform = MultiAugmentWithOriginal(transform, num_augments=4)
    dataset = SimpsonsDataset(transform=multi_transform)

    classes = dataset.class_to_idx
    train_dataset, val_dataset = random_split(
        dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))]
    )

    # val_dataset.dataset.transform = test_transform

    test_dataset = SimpsonsTestDataset(transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8)

    model = SimpsonsClassifier(
        num_classes=len(dataset.classes),
        path_pretrained_weights="../models/save/simpsons_classifier_15.pth",
    )
    model = model.cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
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
    trainer.train(num_epochs=100, val_every_n_epochs=5, patience=10)
    trainer.test(use_tta=True, num_tta=5)

    wandb.finish()
