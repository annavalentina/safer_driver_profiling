import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))


class TCNClassifier(nn.Module):
    def __init__(self, input_features, num_classes, channels=64, dropout=0.2):
        super().__init__()
        self.input = nn.Sequential(nn.Conv1d(input_features, channels, 1),
            nn.BatchNorm1d(channels), nn.ReLU())
        self.blocks = nn.Sequential(ResidualBlock(channels, 1, dropout),
            ResidualBlock(channels, 2, dropout), ResidualBlock(channels, 4, dropout))
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.blocks(self.input(x.transpose(1, 2)))
        return self.classifier(x.mean(dim=2))
