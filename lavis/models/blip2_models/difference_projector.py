import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferenceProjector(nn.Module):
    """MLP mapping concatenated [F_r, F_t] to visual modification trajectory Delta_V."""

    def __init__(self, feature_dim=256):
        super().__init__()
        self.feature_dim = feature_dim

        self.fc1 = nn.Linear(2 * feature_dim, 2 * feature_dim)
        self.ln1 = nn.LayerNorm(2 * feature_dim)

        self.fc2 = nn.Linear(2 * feature_dim, feature_dim)
        self.ln2 = nn.LayerNorm(feature_dim)

        self.fc3 = nn.Linear(feature_dim, feature_dim)
        self._init_weights()

    def _init_weights(self):
        for m in (self.fc1, self.fc2, self.fc3):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, visual_concat):
        h1 = F.relu(self.ln1(self.fc1(visual_concat)))
        h2 = F.relu(self.ln2(self.fc2(h1)))
        return self.fc3(h2)
