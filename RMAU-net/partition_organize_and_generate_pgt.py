import os
import shutil
import random
from typing import List, Dict
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# Setup global device detection (CUDA GPU if available, else CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SYSTEM] Utilizing device for PGT processing: {DEVICE}")

# =====================================================================
# PHASE 1: PYTORCH-ACCELERATED SPECKLE REDUCTION FILTERS (PGT ENGINE)
# =====================================================================

def lee_filter_pytorch(img_tensor: torch.Tensor, size: int = 7, noise_var: float = 0.04) -> torch.Tensor:
    """
    Highly optimized Lee Filter implemented entirely in PyTorch.
    Processes the image on GPU/CPU without any pixel loops.
    Input img_tensor shape: (1, 1, H, W), values in [0, 1]
    """
    pad = size // 2
    # Mirror pad to handle image borders without edge degradation
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    
    # Fast local mean and variance calculation using average pooling
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    
    local_var = torch.clamp(local_mean_sq - local_mean**2, min=0.0)
    
    # Calculate Lee filter weights
    W = local_var / (local_var + noise_var + 1e-8)
    
    # Compute output
    out = local_mean + W * (img_tensor - local_mean)
    return torch.clamp(out, 0.0, 1.0)


def kuan_filter_pytorch(img_tensor: torch.Tensor, size: int = 7, noise_var: float = 0.04) -> torch.Tensor:
    """
    Optimized Kuan Filter in PyTorch.
    Input img_tensor shape: (1, 1, H, W)
    """
    pad = size // 2
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    
    local_var = torch.clamp(local_mean_sq - local_mean**2, min=0.0)
    
    # Kuan signal coefficient of variation formulation
    ci_sq = local_var / (local_mean**2 + 1e-8)
    cu_sq = noise_var
    
    W = (1.0 - cu_sq / (ci_sq + 1e-8)) / (1.0 + cu_sq)
    W = torch.clamp(W, 0.0, 1.0)
    
    out = local_mean + W * (img_tensor - local_mean)
    return torch.clamp(out, 0.0, 1.0)


def frost_filter_pytorch(img_tensor: torch.Tensor, size: int = 5, damping: float = 1.0) -> torch.Tensor:
    """
    Vectorized Frost Filter in PyTorch.
    Uses 'unfold' to compute pixel weights across the spatial domain simultaneously.
    Eliminates nested loops completely, allowing GPU-acceleration.
    Input img_tensor shape: (1, 1, H, W)
    """
    B, C, H, W = img_tensor.shape
    pad = size // 2
    
    # 1. Compute local statistics via average pooling
    img_padded = F.pad(img_tensor, (pad, pad, pad, pad), mode='reflect')
    local_mean = F.avg_pool2d(img_padded, kernel_size=size, stride=1)
    local_mean_sq = F.avg_pool2d(img_padded**2, kernel_size=size, stride=1)
    local_var = torch.clamp(local_mean_sq - local_mean**2, min=0.0)
    local_ci = torch.sqrt(local_var) / (local_mean + 1e-8) # (B, 1, H, W)
    
    # 2. Setup the static spatial distance matrix relative to kernel center
    y, x = torch.meshgrid(
        torch.arange(-pad, pad+1, dtype=torch.float32, device=img_tensor.device),
        torch.arange(-pad, pad+1, dtype=torch.float32, device=img_tensor.device),
        indexing='ij'
    )
    dist = torch.sqrt(x**2 + y**2).view(1, size*size, 1) # (1, K*K, 1)
    
    # 3. Unfold image into sliding local blocks (B, K*K, H*W)
    unfolded = F.unfold(img_tensor, kernel_size=size, padding=pad)
    
    # 4. Flatten the Local Coefficient of Variation map (B, 1, H*W)
    local_ci_flat = local_ci.view(B, 1, H*W)
    
    # 5. Compute the exponential weights: exp(-damping * Ci * dist)
    weights = torch.exp(-damping * local_ci_flat * dist) # Broadcasts to (B, K*K, H*W)
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    
    # 6. Apply weights to local neighborhoods and fold back to image coordinates
    out_flat = (unfolded * weights).sum(dim=1, keepdim=True) # Weighted average
    out = out_flat.view(B, C, H, W)
    
    return torch.clamp(out, 0.0, 1.0)


def srad_filter_pytorch(img_tensor: torch.Tensor, num_iter: int = 30, delta_t: float = 0.05, q0: float = 1.0) -> torch.Tensor:
    """
    SRAD (Anisotropic Diffusion) Filter using PyTorch directional rolling.
    Vectorized computation of differential equations on GPU.
    Input img_tensor shape: (1, 1, H, W)
    """
    I = img_tensor.clone()
    
    for t in range(num_iter):
        # Roll tensors to calculate gradients in cardinal directions
        I_n = torch.roll(I, -1, dims=2) - I
        I_s = torch.roll(I, 1, dims=2) - I
        I_e = torch.roll(I, -1, dims=3) - I
        I_w = torch.roll(I, 1, dims=3) - I
        
        # Calculate local statistics over 5x5 windows
        I_padded = F.pad(I, (2, 2, 2, 2), mode='reflect')
        mean = F.avg_pool2d(I_padded, kernel_size=5, stride=1)
        mean_sq = F.avg_pool2d(I_padded**2, kernel_size=5, stride=1)
        var = torch.clamp(mean_sq - mean**2, min=0.0)
        
        # Instantaneous coefficient of variation q
        q = torch.sqrt(var / (mean**2 + 1e-8))
        q0_t = q0 * np.exp(-0.05 * t)
        
        # Calculate directional diffusion coefficients
        num = q**2 - q0_t**2
        den = q0_t**2 * (1.0 + q0_t**2) + 1e-8
        c = 1.0 / (1.0 + torch.clamp(num, min=0.0) / den)
        
        c_n = c
        c_s = torch.roll(c, 1, dims=2)
        c_w = torch.roll(c, 1, dims=3)
        c_e = c
        
        # Calculate divergence
        div = c_n * I_n + c_s * I_s + c_e * I_e + c_w * I_w
        I = I + (delta_t / 4.0) * div
        I = torch.clamp(I, 0.0, 1.0)
        
    return I


def generate_consensus_pgt_pytorch(img_path: str) -> np.ndarray:
    """
    Loads raw image, transfers it to GPU/CPU memory, processes all 4 filters 
    simultaneously in parallel, and returns the averaged PGT image as a numpy array.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to load image at: {img_path}")
    
    # 1. Convert numpy image to PyTorch tensor on the chosen hardware device
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE) / 255.0
    
    # 2. Run filters in parallel on hardware (using no_grad to prevent memory leakage)
    with torch.no_grad():
        lee = lee_filter_pytorch(img_tensor, size=7, noise_var=0.04)
        kuan = kuan_filter_pytorch(img_tensor, size=7, noise_var=0.04)
        frost = frost_filter_pytorch(img_tensor, size=5, damping=1.0)
        srad = srad_filter_pytorch(img_tensor, num_iter=30, delta_t=0.05, q0=1.0)
        
        # 3. Formulate the consensus image
        consensus_tensor = (lee + kuan + frost + srad) / 4.0
        
    # 4. Bring the final image tensor back to system memory (CPU/Numpy)
    consensus_np = (consensus_tensor.squeeze().cpu().numpy() * 255.0)
    return np.clip(consensus_np, 0, 255).astype(np.uint8)


# =====================================================================
# PHASE 2: DIRECTORY LAYOUT AND AUTOMATION
# =====================================================================

def setup_directories(base_dir: str, classes: List[str]):
    """
    Creates a clean, robust directory tree for medical image training.
    """
    splits = ['train', 'val', 'test']
    subfolders = ['raw', 'pgt']
    
    for split in splits:
        for cls in classes:
            for sub in subfolders:
                path = os.path.join(base_dir, 'data', split, cls, sub)
                os.makedirs(path, exist_ok=True)
    print("[INFO] Project directory structure created successfully!")


def find_images_in_folder(folder_path: str) -> List[str]:
    """
    Scans a local folder and retrieves all raw images recursively.
    """
    if not folder_path or not os.path.exists(folder_path):
        return []
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
    image_paths = []
    
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(valid_extensions):
                image_paths.append(os.path.join(root, file))
                
    return image_paths


def partition_organize_and_generate_pgt(
    source_files: List[str], 
    class_name: str, 
    dest_base: str, 
    seed: int = 42
):
    """
    Partitions raw files into 75% Train / 10% Val / 15% Test, copies raw images, 
    and automatically generates and saves their paired Consensus PGT images!
    """
    random.seed(seed)
    random.shuffle(source_files)
    
    total = len(source_files)
    train_idx = int(total * 0.75)
    val_idx = train_idx + int(total * 0.10)
    
    splits = {
        'train': source_files[:train_idx],
        'val': source_files[train_idx:val_idx],
        'test': source_files[val_idx:]
    }
    
    for split_name, files in splits.items():
        raw_dest_dir = os.path.join(dest_base, 'data', split_name, class_name, 'raw')
        pgt_dest_dir = os.path.join(dest_base, 'data', split_name, class_name, 'pgt')
        
        print(f"[INFO] Processing {split_name} split for {class_name}... (Total: {len(files)} files)")
        
        for file_path in files:
            if os.path.exists(file_path):
                filename = os.path.basename(file_path)
                dest_raw_path = os.path.join(raw_dest_dir, filename)
                dest_pgt_path = os.path.join(pgt_dest_dir, filename)
                
                # 1. Copy the raw ultrasound image
                shutil.copy(file_path, dest_raw_path)
                
                # 2. Compute and save the paired edge-preserved PGT image
                try:
                    # Executes on chosen PyTorch device (CUDA GPU or Vectorized CPU)
                    pgt_img = generate_consensus_pgt_pytorch(file_path)
                    cv2.imwrite(dest_pgt_path, pgt_img)
                except Exception as e:
                    print(f"[WARNING] Error generating PGT for {file_path}: {e}")
                    
    print(f"[SUCCESS] Fully set up {class_name}: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test pairs created.\n")


# =====================================================================
# PHASE 3: PYTORCH DATA PIPELINE
# =====================================================================

class UltrasoundSpeckleDataset(Dataset):
    """
    Custom Dataset to load paired (Raw, PGT) images for supervised model training.
    """
    def __init__(self, root_dir: str, split: str = 'train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_pairs = []
        self.class_labels = []
        
        self.classes = ['CAMUS', 'Nerve', 'Thyroid']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        for cls in self.classes:
            raw_dir = os.path.join(root_dir, 'data', self.split, cls, 'raw')
            pgt_dir = os.path.join(root_dir, 'data', self.split, cls, 'pgt')
            
            if not os.path.exists(raw_dir):
                continue
                
            for filename in os.listdir(raw_dir):
                raw_path = os.path.join(raw_dir, filename)
                pgt_path = os.path.join(pgt_dir, filename)
                
                if os.path.exists(pgt_path):
                    self.image_pairs.append((raw_path, pgt_path))
                    self.class_labels.append(self.class_to_idx[cls])

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        raw_path, pgt_path = self.image_pairs[idx]
        class_label = self.class_labels[idx]
        
        raw_img = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
        pgt_img = cv2.imread(pgt_path, cv2.IMREAD_GRAYSCALE)
        
        raw_tensor = torch.from_numpy(raw_img).unsqueeze(0).float() / 255.0
        pgt_tensor = torch.from_numpy(pgt_img).unsqueeze(0).float() / 255.0
        
        if self.transform:
            raw_tensor = self.transform(raw_tensor)
            pgt_tensor = self.transform(pgt_tensor)
            
        return raw_tensor, pgt_tensor, class_label


def get_balanced_dataloader(dataset: UltrasoundSpeckleDataset, batch_size: int = 16) -> DataLoader:
    """
    Balanced training batch loader.
    """
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Run folder setup and PGT generation first!")
        
    class_counts = torch.bincount(torch.tensor(dataset.class_labels))
    class_weights = 1.0 / class_counts.float()
    sample_weights = [class_weights[label] for label in dataset.class_labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        sampler=sampler, 
        num_workers=4, 
        pin_memory=True
    )


# =====================================================================
# SYSTEM EXECUTION
# =====================================================================

if __name__ == "__main__":
    # Define your training workspace base directory
    PROJECT_BASE_DIR = r"E:\Speckle_reduction_DL"
    CLASSES = ['CAMUS', 'Nerve', 'Thyroid']
    
    setup_directories(PROJECT_BASE_DIR, CLASSES)
    
    # 2. CONFIGURE YOUR REAL SOURCE DOWNLOAD FOLDERS HERE
    RAW_SOURCE_DIRS = {
        'CAMUS': r"E:\Speckle_reduction_DL\data\CAMUS",
        'Nerve': r"E:\Speckle_reduction_DL\data\Nerve",
        'Thyroid': r"E:\Speckle_reduction_DL\data\Thyroid"
    }
    
    print("\n--- Starting Dataset Scan and Processing ---")
    
    for class_name, source_dir in RAW_SOURCE_DIRS.items():
        if "original_downloads" in source_dir or not os.path.exists(source_dir):
            print(f"[!] Warning: Path for '{class_name}' is not configured yet or directory does not exist: {source_dir}")
            print(f"    Please modify RAW_SOURCE_DIRS inside the script with your active download paths.")
            continue
            
        print(f"\nScanning directory for {class_name}: {source_dir}...")
        source_files = find_images_in_folder(source_dir)
        
        if len(source_files) == 0:
            print(f"[!] No valid images found in {source_dir}.")
            continue
            
        print(f"[+] Found {len(source_files)} images for {class_name}. Processing...")
        partition_organize_and_generate_pgt(source_files, class_name, PROJECT_BASE_DIR)
        
    print(f"\n[FINISHED] Check the '{PROJECT_BASE_DIR}/data/' folder to verify the completed splits and PGT images.")