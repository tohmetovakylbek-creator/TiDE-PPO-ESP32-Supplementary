"""
TiDE: Time-series Dense Encoder
Architecture inferred from tide_model_final.pth checkpoint.
Layers: feature_encoder → encoder (3 ResBlocks) → decoder (3 ResBlocks) → final_layer
hidden_size=64, input_dim=24, output_dim=24, num_layers=3
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(size, size),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(size, size),
        )
        self.norm = nn.LayerNorm(size)

    def forward(self, x):
        return self.norm(x + self.layer(x))


class TiDE(nn.Module):
    def __init__(self, input_dim=24, output_dim=24, hidden_size=64, num_layers=3):
        super().__init__()
        self.hidden_size = hidden_size
        self.feature_encoder = nn.Linear(input_dim, hidden_size)
        self.encoder = nn.Sequential(*[ResBlock(hidden_size) for _ in range(num_layers)])
        self.decoder = nn.Sequential(*[ResBlock(hidden_size) for _ in range(num_layers)])
        self.residual_proj = nn.Linear(input_dim, output_dim)
        self.final_layer = nn.Linear(hidden_size, output_dim)

    def encode(self, x):
        """Return latent embedding (variant A)."""
        h = self.feature_encoder(x)
        return self.encoder(h)

    def forward(self, x):
        """Full forward pass: returns forecast (variant B)."""
        h = self.encode(x)
        d = self.decoder(h)
        out = self.final_layer(d) + self.residual_proj(x)
        return out
