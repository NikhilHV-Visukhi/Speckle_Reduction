import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# =====================================================================
# 1. ATTENTION MODULES (CBAM)
# =====================================================================

class ChannelAttention(nn.Module):
    """
    Channel Attention Module (CAM) for CBAM.
    Aggregates spatial channel details using MaxPool and AvgPool, 
    then processes them through a shared Multi-Layer Perceptron (MLP).
    """
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (SAM) for CBAM.
    Identifies 'where' the important structural boundaries exist
    by sliding a large receptive field across spatial pooling outputs.
    """
    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "Kernel size must be 3 or 7"
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class CBAMSkipGate(nn.Module):
    """
    Convolutional Block Attention Module (CBAM) acting as an attention gate on skip paths.
    Suppresses high-frequency speckle noise before concatenation.
    """
    def __init__(self, channels: int, reduction_ratio: int = 16):
        super(CBAMSkipGate, self).__init__()
        self.channel_gate = ChannelAttention(channels, reduction_ratio)
        self.spatial_gate = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.channel_gate(x)
        out = out * self.spatial_gate(out)
        return out


# =====================================================================
# 2. ENHANCED MULTI-SCALE BOTTLENECK (ASPP)
# =====================================================================

class AtrousSpatialPyramidPooling(nn.Module):
    """
    ASPP module utilizing dilated convolutions with rates (d=1, 3, 5, 7).
    Allows capturing both fine nerve structures and vast thyroid borders.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(AtrousSpatialPyramidPooling, self).__init__()
        
        self.conv_r1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_r3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_r5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=5, dilation=5, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_r7 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=7, dilation=7, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.projection = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_r1 = self.conv_r1(x)
        out_r3 = self.conv_r3(x)
        out_r5 = self.conv_r5(x)
        out_r7 = self.conv_r7(x)
        
        out_gp = self.global_pool(x)
        out_gp = F.interpolate(out_gp, size=x.shape[2:], mode='bilinear', align_corners=True)
        
        merged = torch.cat([out_r1, out_r3, out_r5, out_r7, out_gp], dim=1)
        return self.projection(merged)


# =====================================================================
# 3. CORE BLOCKS & RMAU-NET
# =====================================================================

class ResidualEncoderBlock(nn.Module):
    """Double convolution block with a residual bypass connection."""
    def __init__(self, in_channels: int, out_channels: int):
        super(ResidualEncoderBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) + self.shortcut(x))


class DecoderBlock(nn.Module):
    """Decoder block incorporating skip-connection fusion."""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super(DecoderBlock, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block = ResidualEncoderBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip_features: torch.Tensor) -> torch.Tensor:
        up_features = self.up(x)
        if up_features.shape[2:] != skip_features.shape[2:]:
            up_features = F.interpolate(up_features, size=skip_features.shape[2:], mode='bilinear', align_corners=True)
        return self.conv_block(torch.cat([up_features, skip_features], dim=1))


class RMAUNet(nn.Module):
    """Consensus-Target Residual Multi-scale Attention U-Net (RMAU-Net)."""
    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super(RMAUNet, self).__init__()
        
        self.enc1 = ResidualEncoderBlock(in_channels, 64)
        self.enc2 = ResidualEncoderBlock(64, 128)
        self.enc3 = ResidualEncoderBlock(128, 256)
        self.enc4 = ResidualEncoderBlock(256, 512)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = AtrousSpatialPyramidPooling(512, 512)
        
        self.gate1 = CBAMSkipGate(64)
        self.gate2 = CBAMSkipGate(128)
        self.gate3 = CBAMSkipGate(256)
        
        self.dec3 = DecoderBlock(512, 256, 256)
        self.dec2 = DecoderBlock(256, 128, 128)
        self.dec1 = DecoderBlock(128, 64, 64)
        
        self.noise_regressor = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, raw_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s1 = self.enc1(raw_input)
        p1 = self.pool(s1)
        s2 = self.enc2(p1)
        p2 = self.pool(s2)
        s3 = self.enc3(p2)
        p3 = self.pool(s3)
        s4 = self.enc4(p3)
        p4 = self.pool(s4)
        
        b1 = self.bottleneck(p4)
        
        g3 = self.gate3(s3)
        g2 = self.gate2(s2)
        g1 = self.gate1(s1)
        
        d3 = self.dec3(b1, g3)
        d2 = self.dec2(d3, g2)
        d1 = self.dec1(d2, g1)
        
        predicted_noise = self.noise_regressor(d1)
        clean_output = torch.clamp(raw_input - predicted_noise, 0.0, 1.0)
        
        return clean_output, predicted_noise