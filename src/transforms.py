import os
import random
import numpy as np
import torchvision.transforms.v2 as T
from PIL import Image
import torch


# Custom transform to add Gaussian noise
class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=1.0):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean


# Custom transform to add Speckle noise
class AddSpeckleNoise(object):
    """
    Add speckle noise to the image.
    """

    def __init__(self, noise_level=0.1):
        """
        :param noise_level: Standard deviation of the noise distribution
        """
        self.noise_level = noise_level

    def __call__(self, tensor):
        """
        :param tensor: PyTorch tensor, the image on which noise is added
        :return: PyTorch tensor, image with speckle noise
        """
        # Generate speckle noise
        noise = torch.randn_like(tensor) * self.noise_level

        # Add speckle noise to the image
        noisy_tensor = tensor * (1 + noise)

        # Clip the values to be between 0 and 1
        noisy_tensor = torch.clamp(noisy_tensor, 0, 1)

        return noisy_tensor


class AddPoissonNoise(object):
    """
    Add Poisson noise to the image.
    """

    def __init__(self, lam=1.0):
        """
        :param lam: Lambda parameter for Poisson distribution
        """
        self.lam = lam

    def __call__(self, tensor):
        """
        :param tensor: PyTorch tensor, the image to which noise is added
        :return: PyTorch tensor, image with Poisson noise
        """
        # Generate Poisson noise
        noise = torch.poisson(self.lam * torch.ones(tensor.shape))

        # Add Poisson noise to the image
        noisy_tensor = (
            tensor + noise / 255.0
        )  # Assuming the image is scaled between 0 and 1

        # Clip the values to be between 0 and 1
        noisy_tensor = torch.clamp(noisy_tensor, 0, 1)

        return noisy_tensor


# Custom transform to add Salt and Pepper noise
class AddSaltPepperNoise(object):
    def __init__(self, salt_prob=0.05, pepper_prob=0.05):
        self.salt_prob = salt_prob
        self.pepper_prob = pepper_prob

    def __call__(self, tensor):
        noise = torch.rand(tensor.size())
        tensor[(noise < self.salt_prob)] = 1  # Salt noise: setting some pixels to 1
        tensor[(noise > 1 - self.pepper_prob)] = (
            0  # Pepper noise: setting some pixels to 0
        )
        return tensor


class AddRandomBackground(object):
    """隨機加入噪音背景，模擬測試集的複雜場景"""

    def __init__(self, noise_ratio=0.3):
        self.noise_ratio = noise_ratio

    def __call__(self, tensor):
        # 隨機生成背景噪音
        background = torch.rand_like(tensor) * self.noise_ratio
        # 混合原圖與背景（模擬遮擋）
        mask = torch.rand_like(tensor) > 0.7  # 30% 區域加噪音
        return torch.where(mask, background, tensor)


class RandomBackgroundOverlay(object):
    """將角色貼到隨機生成或隨機挑選的背景上"""

    def __init__(self, backgrounds_dir=None, padding_range=(10, 30)):
        self.padding_range = padding_range
        self.background_paths = []
        if backgrounds_dir and os.path.isdir(backgrounds_dir):
            self.background_paths = [
                os.path.join(backgrounds_dir, f)
                for f in os.listdir(backgrounds_dir)
                if f.lower().endswith((".jpg", ".png"))
            ]

    def _build_mask(self, rgba_image):
        arr = np.array(rgba_image)
        r, g, b, _ = arr.T
        dark = (r < 20) & (g < 20) & (b < 20)
        bright = (r > 235) & (g > 235) & (b > 235)
        foreground = ~(dark | bright)
        mask = (foreground * 255).astype(np.uint8)
        return Image.fromarray(mask, mode="L")

    def _generate_background(self, size):
        mode = random.choice(["solid", "noise", "gradient"])
        if mode == "solid":
            color = tuple(random.randint(40, 220) for _ in range(3))
            return Image.new("RGB", size, color)
        if mode == "noise":
            noise = torch.rand(3, size[1], size[0])
            arr = (noise.numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
            return Image.fromarray(arr, mode="RGB")
        # gradient
        start = np.array([random.randint(0, 255) for _ in range(3)], dtype=float)
        end = np.array([random.randint(0, 255) for _ in range(3)], dtype=float)
        gradient = np.linspace(start, end, num=size[1], dtype=float)
        gradient = np.tile(gradient[:, None, :], (1, size[0], 1))
        return Image.fromarray(gradient.astype(np.uint8), mode="RGB")

    def __call__(self, image):
        img = image.convert("RGBA")
        mask = self._build_mask(img)

        pad_x = random.randint(*self.padding_range)
        pad_y = random.randint(*self.padding_range)
        new_size = (img.width + 2 * pad_x, img.height + 2 * pad_y)

        if self.background_paths:
            background = Image.open(random.choice(self.background_paths)).convert("RGB")
            background = background.resize(new_size, Image.BICUBIC)
        else:
            background = self._generate_background(new_size)

        background = background.convert("RGBA")
        background.paste(img, (pad_x, pad_y), mask)
        return background.convert("RGB")


# Define the image augmentation transformations
transform = T.Compose(
    [
        T.RandomApply([RandomBackgroundOverlay()], p=1),
        T.Resize((224, 224)),
        T.ToTensor(),  # Convert PIL image to tensor
        T.RandomApply([T.RandomHorizontalFlip()], p=0.1),
        T.RandomApply([T.RandomVerticalFlip()], p=0.1),
        T.RandomApply([T.RandomRotation(10)], p=0.1),
        T.RandomApply(
            [T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)],
            p=0.1,
        ),
        T.RandomGrayscale(p=0.1),
        T.RandomInvert(p=0.1),
        T.RandomPosterize(bits=2, p=0.1),
        T.RandomApply([T.RandomSolarize(threshold=1.0)], p=0.05),
        T.RandomApply([T.RandomAdjustSharpness(sharpness_factor=2)], p=0.1),
        T.RandomApply([AddGaussianNoise(0.0, 0.05)], p=0.1),  # mean and std
        T.RandomApply([AddPoissonNoise(lam=0.1)], p=0.1),  # mean and std
        T.RandomApply([AddSpeckleNoise(noise_level=0.1)], p=0.1),
        T.RandomApply([AddSaltPepperNoise(salt_prob=0.05, pepper_prob=0.05)], p=0.1),
        T.RandomApply([T.RandomPerspective(distortion_scale=0.6, p=1.0)], p=0.1),
        T.RandomApply(
            [T.RandomAffine(degrees=(30, 70), translate=(0.1, 0.3), scale=(0.5, 0.75))],
            p=0.1,
        ),
        T.RandomApply([T.ElasticTransform(alpha=250.0)], p=0.1),
        T.RandomApply([T.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5.0))], p=0.1),
        T.RandomApply([AddGaussianNoise(0.0, 0.001)], p=1.0),  # mean and std
        # T.ToPILImage(),  # Convert tensor back to PIL image for saving
    ]
)

test_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),  # Convert PIL image to tensor
    ]
)


class MultiAugmentWithOriginal(object):
    """
    一張圖片變成 1 個原始版本 + 多個增強版本
    """

    def __init__(self, transform, num_augments=4):
        """
        :param transform: 基礎 transform pipeline（包含 ToTensor）
        :param num_augments: 每張圖片要生成幾個增強版本（不含原始）
        """
        self.transform = transform
        self.num_augments = num_augments

    def __call__(self, image):
        """
        :param image: PIL 圖像
        :return: 增強圖片堆疊 [1 + num_augments, 3, 224, 224]
                 包含 1 個原始 + num_augments 個增強版本
        """
        images_list = []

        # 先加入原始圖片（無隨機增強，只有基本 resize + toTensor + normalize）
        base_transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
            ]
        )
        original = base_transform(image)
        images_list.append(original)

        # 再加入多個增強版本
        for _ in range(self.num_augments):
            augmented = self.transform(image)
            images_list.append(augmented)

        # 堆疊成 [1 + num_augments, 3, 224, 224]
        return torch.stack(images_list)
