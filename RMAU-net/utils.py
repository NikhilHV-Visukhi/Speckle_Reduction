import math
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

# =====================================================================
# 1. EVALUATION METRICS ENGINE
# =====================================================================

class MetricCalculator:
    """Computes academic-grade performance evaluation metrics."""
    @staticmethod
    def calculate_psnr(pred: np.ndarray, target: np.ndarray) -> float:
        mse = np.mean((pred - target) ** 2)
        if mse == 0:
            return 100.0
        max_pixel = 1.0 if pred.max() <= 1.0 else 255.0
        return float(20 * math.log10(max_pixel / math.sqrt(mse)))

    @staticmethod
    def calculate_ssim(pred: np.ndarray, target: np.ndarray) -> float:
        img1 = pred.astype(np.float64)
        img2 = target.astype(np.float64)
        
        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
        
        sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - (mu1 ** 2)
        sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - (mu2 ** 2)
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - (mu1 * mu2)
        
        c1 = (0.01 * 255) ** 2 if pred.max() > 1.0 else (0.01) ** 2
        c2 = (0.03 * 255) ** 2 if pred.max() > 1.0 else (0.03) ** 2
        
        ssim_map = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / ((mu1**2 + mu2**2 + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8)
        return float(np.mean(ssim_map))

    @staticmethod
    def calculate_epi(pred: np.ndarray, target: np.ndarray) -> float:
        """
        Calculates the Edge Preservation Index (EPI).
        Values closer to 1 signify perfect edge preservation.
        """
        lap_pred = cv2.Laplacian(pred.astype(np.float32), cv2.CV_32F)
        lap_target = cv2.Laplacian(target.astype(np.float32), cv2.CV_32F)
        
        p_diff = lap_pred - np.mean(lap_pred)
        t_diff = lap_target - np.mean(lap_target)
        
        numerator = np.sum(p_diff * t_diff)
        denominator = np.sqrt(np.sum(p_diff**2) * np.sum(t_diff**2) + 1e-8)
        return float(numerator / denominator)

    @staticmethod
    def calculate_speckle_index(img: np.ndarray) -> float:
        """
        Calculates the Speckle Index (SI) / Coefficient of Variation (CoV).
        Formula: $SI = \sigma / \mu$
        where \sigma is standard deviation and \mu is mean intensity.
        Lower values correspond to smoother homogeneous tissue regions.
        """
        img_float = img.astype(np.float64)
        mean_val = np.mean(img_float)
        std_val = np.std(img_float)
        if mean_val == 0:
            return 0.0
        return float(std_val / mean_val)

    @staticmethod
    def calculate_ssi(pred: np.ndarray, target_raw: np.ndarray) -> float:
        """
        Calculates the Speckle Suppression Index (SSI).
        Formula: $SSI = \frac{SI_{processed}}{SI_{raw}} = \frac{\sigma_{pred} / \mu_{pred}}{\sigma_{raw} / \mu_{raw}}$
        SSI < 1.0 indicates successful speckle suppression. Lower is better.
        """
        si_pred = MetricCalculator.calculate_speckle_index(pred)
        si_raw = MetricCalculator.calculate_speckle_index(target_raw)
        if si_raw == 0:
            return 1.0
        return float(si_pred / si_raw)

# =====================================================================
# 2. EDGE-PRESERVING LOSS FUNCTION
# =====================================================================

class UltrasoundCompositeLoss(nn.Module):
    """Composite loss utilizing Sobel gradient constraints."""
    def __init__(self, charbonnier_eps: float = 1e-3, w_charb: float = 1.0, 
                 w_ssim: float = 0.5, w_edge: float = 0.8, w_reg: float = 0.01):
        super(UltrasoundCompositeLoss, self).__init__()
        self.charbonnier_eps = charbonnier_eps
        self.w_charb = w_charb
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.w_reg = w_reg
        
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x_filter', sobel_x)
        self.register_buffer('sobel_y_filter', sobel_y)

    def compute_charbonnier(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.charbonnier_eps ** 2))

    def compute_ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mu_x = F.avg_pool2d(pred, kernel_size=11, stride=1, padding=5)
        mu_y = F.avg_pool2d(target, kernel_size=11, stride=1, padding=5)
        sigma_x_sq = F.avg_pool2d(pred**2, kernel_size=11, stride=1, padding=5) - mu_x**2
        sigma_y_sq = F.avg_pool2d(target**2, kernel_size=11, stride=1, padding=5) - mu_y**2
        sigma_xy = F.avg_pool2d(pred * target, kernel_size=11, stride=1, padding=5) - (mu_x * mu_y)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return 1.0 - torch.mean(((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x_sq + sigma_y_sq + c2) + 1e-8))

    def compute_edge_gradients(self, x: torch.Tensor) -> torch.Tensor:
        grad_x = F.conv2d(x, self.sobel_x_filter, padding=1)
        grad_y = F.conv2d(x, self.sobel_y_filter, padding=1)
        return torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, noise_map: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss_charb = self.compute_charbonnier(pred, target)
        loss_ssim = self.compute_ssim_loss(pred, target)
        
        grad_pred = self.compute_edge_gradients(pred)
        grad_target = self.compute_edge_gradients(target)
        loss_edge = self.compute_charbonnier(grad_pred, grad_target)
        loss_reg = torch.mean(torch.abs(noise_map))
        
        total_loss = (self.w_charb * loss_charb + self.w_ssim * loss_ssim + 
                      self.w_edge * loss_edge + self.w_reg * loss_reg)
                      
        return {'loss': total_loss, 'charbonnier': loss_charb, 'ssim': loss_ssim, 'edge': loss_edge, 'reg': loss_reg}