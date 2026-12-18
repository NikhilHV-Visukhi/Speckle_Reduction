import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from model import RMAUNet
from dataset import DomainUltrasoundDataset
from utils import MetricCalculator

def evaluate_model(target_domain: str, use_finetuned: bool):
    device = config.DEVICE
    
    # 1. Setup Path and Checkpoint
    checkpoint_filename = f"best_finetuned_{target_domain.lower()}.pth" if use_finetuned else f"best_model_{target_domain.lower()}.pth"
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, checkpoint_filename)
    
    if not os.path.exists(checkpoint_path):
        print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
        return

    # 2. Load Model
    model = RMAUNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 3. Load Dataset
    test_dataset = DomainUltrasoundDataset(split='test', target_domain=target_domain)
    # Using batch_size=1 to ensure we can debug individual images
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    print(f"\n--- Starting Evaluation for '{target_domain}' ---")
    print(f"Total items found: {len(test_dataset)}")
    
    all_psnr, all_ssim, all_epi = [], [], []
    all_input_si, all_output_si, all_ssi = [], [], []
    all_roi_input_si, all_roi_output_si, all_roi_ssi = [], [], []
    
    with torch.no_grad():
        for i, (raw_batch, pgt_batch) in enumerate(test_loader):
            raw_batch = raw_batch.to(device)
            denoised, _ = model(raw_batch)
            
            # Squeeze to get (H, W)
            d_img = denoised.cpu().squeeze().numpy()
            r_img = raw_batch.cpu().squeeze().numpy()
            p_img = pgt_batch.squeeze().numpy()
            
            # --- Global Metrics ---
            all_psnr.append(MetricCalculator.calculate_psnr(d_img, p_img))
            all_ssim.append(MetricCalculator.calculate_ssim(d_img, p_img))
            all_epi.append(MetricCalculator.calculate_epi(d_img, p_img))
            all_input_si.append(MetricCalculator.calculate_speckle_index(r_img))
            all_output_si.append(MetricCalculator.calculate_speckle_index(d_img))
            all_ssi.append(MetricCalculator.calculate_ssi(d_img, r_img))
            
            # --- ROI Speckle Metrics ---
            h, w = d_img.shape
            if h >= 64 and w >= 64:
                cy, cx = h // 2, w // 2
                r = 32
                roi_d = d_img[cy-r:cy+r, cx-r:cx+r]
                roi_r = r_img[cy-r:cy+r, cx-r:cx+r]
                
                mean_r, std_r = np.mean(roi_r), np.std(roi_r)
                mean_d, std_d = np.mean(roi_d), np.std(roi_d)
                
                roi_si_in = std_r / mean_r if mean_r > 0 else 0.0
                roi_si_out = std_d / mean_d if mean_d > 0 else 0.0
                roi_ssi_val = roi_si_out / roi_si_in if roi_si_in > 0 else 1.0
                
                all_roi_input_si.append(roi_si_in)
                all_roi_output_si.append(roi_si_out)
                all_roi_ssi.append(roi_ssi_val)
                print(f"Image {i+1}: ROI processed successfully.")
            else:
                print(f"Image {i+1}: SKIPPED ROI (Image size {h}x{w} is too small for 64x64 crop).")

    # 4. Results
    if not all_psnr:
        print("\n[CRITICAL] No metrics collected. Dataset may be empty or incompatible.")
        return

    print(f"\n==========================================")
    print(f"FINAL TEST METRICS RESULTS")
    print(f"==========================================")
    print(f"Average PSNR: {np.mean(all_psnr):.3f} dB")
    print(f"Average SSIM: {np.mean(all_ssim):.4f}")
    print(f"Average EPI:  {np.mean(all_epi):.4f}")
    print(f"------------------------------------------")
    print(f"GLOBAL SPECKLE METRICS:")
    print(f"  Input SI:  {np.mean(all_input_si):.4f}")
    print(f"  Output SI: {np.mean(all_output_si):.4f}")
    print(f"  SSI:       {np.mean(all_ssi):.4f}")
    print(f"------------------------------------------")
    print(f"ROI SPECKLE METRICS ({len(all_roi_ssi)} images):")
    print(f"  ROI Input SI:  {np.mean(all_roi_input_si):.4f}")
    print(f"  ROI Output SI: {np.mean(all_roi_output_si):.4f}")
    print(f"  ROI SSI:       {np.mean(all_roi_ssi):.4f}")
    print(f"==========================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, default="Nerve")
    parser.add_argument("--finetuned", action="store_true", default=True)
    args = parser.parse_args()
    
    evaluate_model(target_domain=args.domain, use_finetuned=args.finetuned)