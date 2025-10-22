import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class SimpsonsDataset(Dataset):
    def __init__(self, root_dir="../data/train", transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.samples = []

        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if os.path.isdir(cls_dir):
                for img_name in os.listdir(cls_dir):
                    img_path = os.path.join(cls_dir, img_name)
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")  
        if self.transform:
            image = self.transform(image)
        return image, label


class SimpsonsTestDataset(Dataset):
    def __init__(
        self, root_dir="../test-renamed_images/test-renamed_images/", transform=None
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = sorted(
            os.listdir(root_dir)
        ) 

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name = self.samples[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        img_id = int(img_name.split(".")[0])
        return image, img_id


if __name__ == "__main__":
    data = SimpsonsDataset()
    test_data = SimpsonsTestDataset()