# dataset.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from atss_features import extract_atss_features

class UltrasoundN2VDataset(Dataset):
    def __init__(self, root_dir="data/train", patch_size=64, blindspot_size=5):
        self.paths = [os.path.join(root_dir, f) for f in os.listdir(root_dir)
                      if f.lower().endswith(('.png', '.jpg', '.tif', '.jpeg'))]
        self.patch_size = patch_size
        self.blindspot_size = blindspot_size  # larger for speckle correlation

    def __len__(self):
        return len(self.paths) * 16  # oversample patches per image

    def __getitem__(self, idx):
        img_idx = idx // 16
        img = cv2.imread(self.paths[img_idx], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError

        # Extract ATSS features (7 channels)
        features = extract_atss_features(img)  # (H, W, 7)

        # Random patch crop
        h, w, _ = features.shape
        y = np.random.randint(0, h - self.patch_size)
        x = np.random.randint(0, w - self.patch_size)
        patch = features[y:y+self.patch_size, x:x+self.patch_size]  # (ps, ps, 7)

        # Create blind-spot mask (center pixels masked)
        mask = np.ones((self.patch_size, self.patch_size), dtype=np.float32)
        bs = self.blindspot_size // 2
        mask[bs:-bs, bs:-bs] = 0  # blind center region

        patch_tensor = torch.from_numpy(patch).permute(2, 0, 1).float()  # (7, ps, ps)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()        # (1, ps, ps)

        return patch_tensor, mask_tensor  # input features + mask for loss