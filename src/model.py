import torch
import torch.nn as nn
from torchvision import models


class SimpsonsClassifier(nn.Module):
    def __init__(
        self,
        num_classes=42,
        path_pretrained_weights=None,
    ):
        super(SimpsonsClassifier, self).__init__()
        self.model = models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1)
        # self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.model.classifier[-1] = nn.Linear(self.model.classifier[-1].in_features, num_classes)

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes),
        )

        if path_pretrained_weights:
            self.load_pretrained_weights(path_pretrained_weights)

    def load_pretrained_weights(self, path):
        state_dict = torch.load(path)
        if any(k.startswith("model.") for k in state_dict.keys()):
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
        self.model.load_state_dict(state_dict)

    def forward(self, x):
        return self.model(x)
