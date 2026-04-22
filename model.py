import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoHeadCNN(nn.Module):
    def __init__(self, num_classes_1: int = 10, num_classes_2: int = 10):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32,
                               kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128,
                               kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout_conv = nn.Dropout2d(p=0.25)

        self.feature_dim = 128 * 7 * 7

        self.head1 = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes_1),
        )

        self.head2 = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes_2),
        )

    def forward(self, x: torch.Tensor, head: int = 1) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout_conv(x)

        x = x.view(x.size(0), -1)

        if head == 1:
            return self.head1(x)
        else:
            return self.head2(x)

    def _shared_modules(self):
        return [
            (self.conv1, self.bn1),
            (self.conv2, self.bn2),
            (self.conv3, self.bn3),
        ]

    def freeze_shared(self):
        for conv, bn in self._shared_modules():
            for param in list(conv.parameters()) + list(bn.parameters()):
                param.requires_grad = False

    def unfreeze_shared(self):
        for conv, bn in self._shared_modules():
            for param in list(conv.parameters()) + list(bn.parameters()):
                param.requires_grad = True

    def freeze_first_n_conv(self, n: int):
        for i, (conv, bn) in enumerate(self._shared_modules()):
            if i >= n:
                break
            for param in list(conv.parameters()) + list(bn.parameters()):
                param.requires_grad = False

    def randomize_all_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for param in self.parameters():
            param.requires_grad = True

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
