import torch
import torch.nn as nn
from torchvision import models


class SimpsonsClassifier(nn.Module):
    def __init__(
        self,
        num_classes=42,
        path_pretrained_weights=None,
        backbone="swin_b",  # "maxvit_t", "swin_b", "swin_l", "vit_b_16"
    ):
        super(SimpsonsClassifier, self).__init__()
        self.backbone = backbone

        if backbone == "maxvit_t":
            self.model = models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1)
            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(0.2),
                nn.Linear(in_features, num_classes),
            )

        elif backbone == "swin_b":
            self.model = models.swin_b(weights=models.Swin_B_Weights.IMAGENET1K_V1)
            in_features = self.model.head.in_features
            self.model.head = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(0.2),
                nn.Linear(in_features, num_classes),
            )

        elif backbone == "swin_l":
            self.model = models.swin_l(weights=models.Swin_L_Weights.IMAGENET1K_V1)
            in_features = self.model.head.in_features
            self.model.head = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(0.2),
                nn.Linear(in_features, num_classes),
            )

        elif backbone == "vit_b_16":
            self.model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
            in_features = self.model.heads.head.in_features
            self.model.heads.head = nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Dropout(0.2),
                nn.Linear(in_features, num_classes),
            )

        if path_pretrained_weights:
            self.load_pretrained_weights(path_pretrained_weights)

    def load_pretrained_weights(self, path):
        state_dict = torch.load(path)
        if any(k.startswith("model.") for k in state_dict.keys()):
            state_dict = {
                k.replace("model.", ""): v
                for k, v in state_dict.items()
                if k.startswith("model.")
            }
        self.model.load_state_dict(state_dict, strict=False)

    def forward(self, x):
        return self.model(x)
