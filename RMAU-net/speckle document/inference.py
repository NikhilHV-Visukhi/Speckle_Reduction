import os
import glob
import cv2
import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torchvision.transforms as transforms

# Necessary imports for your specific model
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# =====================================================================
# 1. MODEL ARCHITECTURE (RMAU-Net)
# =====================================================================

class ChannelAttention(nn.Module):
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
    def __init__(self, channels: int, reduction_ratio: int = 16):
        super(CBAMSkipGate, self).__init__()
        self.channel_gate = ChannelAttention(channels, reduction_ratio)
        self.spatial_gate = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.channel_gate(x)
        out = out * self.spatial_gate(out)
        return out


class AtrousSpatialPyramidPooling(nn.Module):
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


class ResidualEncoderBlock(nn.Module):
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

# =====================================================================
# 2. METRICS FUNCTIONS
# =====================================================================
def calculate_speckle_index(img):
    mean_val = np.mean(img)
    if mean_val == 0:
        return 0
    return np.std(img) / mean_val

def calculate_epi(img_in, img_out):
    laplacian_in = cv2.Laplacian(img_in, cv2.CV_32F)
    laplacian_out = cv2.Laplacian(img_out, cv2.CV_32F)
    
    sum_in = np.sum(np.abs(laplacian_in))
    if sum_in == 0:
        return 0
    return np.sum(np.abs(laplacian_out)) / sum_in

# =====================================================================
# 3. MAIN INFERENCE SCRIPT
# =====================================================================
def run_inference(input_folder, pth_file_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize RMAUNet model
    model = RMAUNet().to(device)
    
    try:
        checkpoint = torch.load(pth_file_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"\nError loading model weights:\n{e}\n")
        return

    model.eval() 

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    image_paths = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff'):
        image_paths.extend(glob.glob(os.path.join(input_folder, ext)))

    if not image_paths:
        print(f"No images found in {input_folder}")
        return

    print("-" * 95)
    print(f"{'Image Name':<20} | {'Input SI':<10} | {'Output SI':<10} | {'PSNR (dB)':<10} | {'SSIM':<10} | {'EPI':<10}")
    print("-" * 95)

    with torch.no_grad():
        for img_path in image_paths:
            img_name = os.path.basename(img_path)
            
            original_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if original_img is None:
                print(f"Could not read {img_name}, skipping.")
                continue

            img_float = original_img.astype(np.float32) / 255.0

            # Prepare tensor and add batch/channel dimensions
            input_tensor = transform(original_img).unsqueeze(0).to(device)

            # Forward pass (Unpacking the tuple returned by RMAUNet)
            clean_output, _ = model(input_tensor)

            # Post-process output tensor
            output_tensor = clean_output.squeeze().cpu().numpy()
            
            output_tensor = np.clip(output_tensor, 0, 1)
            output_img_8bit = (output_tensor * 255.0).astype(np.uint8)

            # Calculate Metrics
            in_si = calculate_speckle_index(img_float)
            out_si = calculate_speckle_index(output_tensor)
            epi_val = calculate_epi(img_float, output_tensor)
            
            data_range = 1.0 
            psnr_val = psnr(img_float, output_tensor, data_range=data_range)
            ssim_val = ssim(img_float, output_tensor, data_range=data_range)

            # Save the despeckled image
            save_path = os.path.join(output_folder, f"despeckled_{img_name}")
            cv2.imwrite(save_path, output_img_8bit)

            print(f"{img_name:<20} | {in_si:<10.4f} | {out_si:<10.4f} | {psnr_val:<10.4f} | {ssim_val:<10.4f} | {epi_val:<10.4f}")

    print("-" * 95)
    print(f"Processing complete. Despeckled images saved to: {output_folder}")

# =====================================================================
# 4. EXECUTE SCRIPT
# =====================================================================
if __name__ == "__main__":
    INPUT_DIR = r"E:\Speckle_reduction_DL\speckle document\input_images\Thyroid" 
    PTH_PATH = r"E:\Speckle_reduction_DL\speckle document\checkpoints\best_finetuned_thyroid.pth"
    OUTPUT_DIR = r"E:\Speckle_reduction_DL\speckle document\output_images\Thyroid"
    
    run_inference(INPUT_DIR, PTH_PATH, OUTPUT_DIR)