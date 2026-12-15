import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic Depth per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class SEBlock1D(nn.Module):
    """Masked Squeeze-and-Excitation channel attention gate."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.SiLU(),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, C, T), mask: (B, 1, T) boolean
        if mask is not None:
            valid_counts = mask.sum(dim=-1).clamp(min=1.0)
            scale = (x * mask).sum(dim=-1) / valid_counts
        else:
            scale = x.mean(dim=-1)
        return x * self.fc(scale).unsqueeze(-1)


class Conv1DBlock(nn.Module):
    """Upgraded Depthwise-Separable Residual Block with dilation, SE, and DropPath."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.2,
        drop_path: float = 0.1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2

        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels, reduction=8)
        self.dropout = nn.Dropout1d(dropout)  # Drops whole channels across time
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x = F.silu(self.bn1(self.dw_conv(x)))
        x = self.bn2(self.pw_conv(x))
        if mask is not None:
            x = x * mask
        x = self.se(x, mask=mask)
        x = self.dropout(x)
        return residual + self.drop_path(x)


class MultiHeadAttentionPooling(nn.Module):
    """Multi-head masked temporal pooling to capture start, stroke, and end phases."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.attn = nn.Linear(channels, num_heads)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, C), mask: (B, T) boolean
        B, T, C = x.shape
        scores = self.attn(x)  # (B, T, H)

        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=1)  # (B, T, H)
        x_heads = x.view(B, T, self.num_heads, self.head_dim)
        pooled = torch.einsum("bth,bthd->bhd", weights, x_heads).reshape(B, C)
        return self.proj(pooled)


class HighAccuracySignNet(nn.Module):
    def __init__(
        self,
        in_features: int = 567,
        num_classes: int = 2731,
        hidden_dim: int = 384,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )

        # Progressive dilation expands receptive field from 13 frames -> 37 frames
        self.blocks = nn.ModuleList([
            Conv1DBlock(hidden_dim, kernel_size=5, dilation=1, dropout=dropout, drop_path=0.05),
            Conv1DBlock(hidden_dim, kernel_size=5, dilation=2, dropout=dropout, drop_path=0.10),
            Conv1DBlock(hidden_dim, kernel_size=5, dilation=4, dropout=dropout, drop_path=0.15),
            Conv1DBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout, drop_path=0.20),
        ])

        self.norm = nn.LayerNorm(hidden_dim)
        self.pool = MultiHeadAttentionPooling(hidden_dim, num_heads=4)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, num_classes),
        )

        # Tie weights between input projection and classifier if dimensions match (optional)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Derive active frame mask directly from non-zero input frames: (B, T)
        # Ensure at least 1 frame is True in case a sample is completely zeroed out
        frame_mask = x.abs().sum(dim=-1) > 0
        all_zero = ~frame_mask.any(dim=1, keepdim=True)
        frame_mask = frame_mask | all_zero

        x = self.input_proj(x)              # (B, T, C)
        x = x.transpose(1, 2)               # (B, C, T)
        mask_1d = frame_mask.unsqueeze(1)   # (B, 1, T)

        for block in self.blocks:
            x = block(x, mask=mask_1d)

        x = self.norm(x.transpose(1, 2))    # (B, T, C)
        x = self.pool(x, mask=frame_mask)   # (B, C)
        return self.classifier(x)           # (B, num_classes)
