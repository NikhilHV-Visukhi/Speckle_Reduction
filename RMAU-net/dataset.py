import os
import shutil
import random
from typing import List, Tuple
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import config

# =====================================================================
# VECTORIZED GRAPHICS FILTERS FOR PSEUDO-GROUND TRUTH (PGT)
# =====================================================================

def lee_filter_pytorch(img_tensor: torch.Tensor, size: int = 7, noise_var: float = 0.04) -> torch.Tensor:
    pad = size // 2
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    local_var = torch.clamp(local_mean_sq - local_mean**2, min=0.0)
    W = local_var / (local_var + noise_var + 1e-8)
    return torch.clamp(local_mean + W * (img_tensor - local_mean), 0.0, 1.0)


def kuan_filter_pytorch(img_tensor: torch.Tensor, size: int = 7, noise_var: float = 0.04) -> torch.Tensor:
    pad = size // 2
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    local_var = torch.clamp(local_mean_sq - local_mean**2, min=0.0)
    ci_sq = local_var / (local_mean**2 + 1e-8)
    W = torch.clamp((1.0 - noise_var / (ci_sq + 1e-8)) / (1.0 + noise_var), 0.0, 1.0)
    return torch.clamp(local_mean + W * (img_tensor - local_mean), 0.0, 1.0)


def frost_filter_pytorch(img_tensor: torch.Tensor, size: int = 5, damping: float = 1.0) -> torch.Tensor:
    B, C, H, W = img_tensor.shape
    pad = size // 2
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    local_ci = torch.sqrt(torch.clamp(local_mean_sq - local_mean**2, min=0.0)) / (local_mean + 1e-8)
    
    y, x = torch.meshgrid(
        torch.arange(-pad, pad+1, dtype=torch.float32, device=img_tensor.device),
        torch.arange(-pad, pad+1, dtype=torch.float32, device=img_tensor.device),
        indexing='ij'
    )
    dist = torch.sqrt(x**2 + y**2).view(1, size*size, 1)
    unfolded = F.unfold(img_tensor, kernel_size=size, padding=pad)
    local_ci_flat = local_ci.view(B, 1, H*W)
    weights = torch.exp(-damping * local_ci_flat * dist)
    weights /= (weights.sum(dim=1, keepdim=True) + 1e-8)
    
    return torch.clamp((unfolded * weights).sum(dim=1, keepdim=True).view(B, C, H, W), 0.0, 1.0)


def srad_filter_pytorch(img_tensor: torch.Tensor, num_iter: int = 30, delta_t: float = 0.05, q0: float = 1.0) -> torch.Tensor:
    I = img_tensor.clone()
    for t in range(num_iter):
        I_n = torch.roll(I, -1, dims=2) - I
        I_s = torch.roll(I, 1, dims=2) - I
        I_e = torch.roll(I, -1, dims=3) - I
        I_w = torch.roll(I, 1, dims=3) - I
        
        I_padded = F.pad(I, (2, 2, 2, 2), mode='reflect')
        mean = F.avg_pool2d(I_padded, kernel_size=5, stride=1)
        mean_sq = F.avg_pool2d(I_padded**2, kernel_size=5, stride=1)
        var = torch.clamp(mean_sq - mean**2, min=0.0)
        
        q = torch.sqrt(var / (mean**2 + 1e-8))
        q0_t = q0 * np.exp(-0.05 * t)
        c = 1.0 / (1.0 + torch.clamp(q**2 - q0_t**2, min=0.0) / (q0_t**2 * (1.0 + q0_t**2) + 1e-8))
        
        div = c * I_n + torch.roll(c, 1, dims=2) * I_s + c * I_e + torch.roll(c, 1, dims=3) * I_w
        I = torch.clamp(I + (delta_t / 4.0) * div, 0.0, 1.0)
    return I


def generate_consensus_pgt_pytorch(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(config.DEVICE) / 255.0
    
    with torch.no_grad():
        lee = lee_filter_pytorch(img_tensor, size=7)
        kuan = kuan_filter_pytorch(img_tensor, size=7)
        frost = frost_filter_pytorch(img_tensor, size=5)
        srad = srad_filter_pytorch(img_tensor, num_iter=30)
        consensus = (lee + kuan + frost + srad) / 4.0
        
    return np.clip(consensus.squeeze().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)

# =====================================================================
# DATASET CREATION AND MANAGEMENT MODULES
# =====================================================================

def setup_directories():
    splits, subfolders = ['train', 'val', 'test'], ['raw', 'pgt']
    for split in splits:
        for cls in config.RAW_SOURCE_DIRS.keys():
            for sub in subfolders:
                os.makedirs(os.path.join(config.PROJECT_BASE_DIR, "dataset", split, cls, sub), exist_ok=True)
    print("[DATASET] File hierarchy generated successfully!")


def find_images_in_folder(folder_path: str) -> List[str]:
    if not folder_path or not os.path.exists(folder_path):
        return []
    valid_exts, paths = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'), []
    for root, _, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith(valid_exts):
                paths.append(os.path.join(root, f))
    return paths


def partition_organize_and_generate_pgt(source_files: List[str], class_name: str, seed: int = 42):
    random.seed(seed)
    random.shuffle(source_files)
    total = len(source_files)
    t_idx = int(total * 0.75)
    v_idx = t_idx + int(total * 0.10)
    
    splits = {'train': source_files[:t_idx], 'val': source_files[t_idx:v_idx], 'test': source_files[v_idx:]}
    
    for split_name, files in splits.items():
        raw_dir = os.path.join(config.PROJECT_BASE_DIR, 'data', split_name, class_name, 'raw')
        pgt_dir = os.path.join(config.PROJECT_BASE_DIR, 'data', split_name, class_name, 'pgt')
        print(f"[DATASET] Building '{split_name}' split for {class_name}... ({len(files)} files)")
        
        for file_path in files:
            if os.path.exists(file_path):
                fn = os.path.basename(file_path)
                shutil.copy(file_path, os.path.join(raw_dir, fn))
                try:
                    pgt_img = generate_consensus_pgt_pytorch(file_path)
                    cv2.imwrite(os.path.join(pgt_dir, fn), pgt_img)
                except Exception as e:
                    print(f"  [ERROR] Filter generation failed for {file_path}: {e}")
    print(f"[DATASET] Run finished for {class_name}.\n")


class DomainUltrasoundDataset(Dataset):
    """Option B Domain-Specific paired raw-PGT Dataset."""
    def __init__(self, split: str = 'train', target_domain: str = 'Nerve'):
        self.image_pairs = []
        raw_dir = os.path.join(config.PROJECT_BASE_DIR, 'dataset', split, target_domain, 'raw')
        pgt_dir = os.path.join(config.PROJECT_BASE_DIR, 'dataset', split, target_domain, 'pgt')
        
        if not os.path.exists(raw_dir) or not os.path.exists(pgt_dir):
            return
            
        for fn in os.listdir(raw_dir):
            rp, pp = os.path.join(raw_dir, fn), os.path.join(pgt_dir, fn)
            if os.path.exists(pp):
                self.image_pairs.append((rp, pp))

    def __len__(self) -> int:
        return len(self.image_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rp, pp = self.image_pairs[idx]
        raw_img = cv2.resize(cv2.imread(rp, cv2.IMREAD_GRAYSCALE), config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        pgt_img = cv2.resize(cv2.imread(pp, cv2.IMREAD_GRAYSCALE), config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        
        return (torch.from_numpy(raw_img).unsqueeze(0).float() / 255.0,
                torch.from_numpy(pgt_img).unsqueeze(0).float() / 255.0)


if __name__ == "__main__":
    setup_directories()
    for domain, src_path in config.RAW_SOURCE_DIRS.items():
        if os.path.exists(src_path):
            files = find_images_in_folder(src_path)
            if files:
                print(f"[DATASET] Scanning '{src_path}' for {domain}...")
                partition_organize_and_generate_pgt(files, domain)