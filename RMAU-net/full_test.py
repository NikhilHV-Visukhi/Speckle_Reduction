import os
import argparse
import cv2
import numpy as np
import pandas as pd
import torch

# Import your existing project modules
import config
from model import RMAUNet
from utils import MetricCalculator

def evaluate_full_dataset(domain):
    print(f"\n--- Starting Full Dataset Evaluation for {domain} ---")
    
    # 1. Setup Paths dynamically from config
    raw_dir = os.path.join(config.PROJECT_BASE_DIR, "dataset", "test", domain, "raw")
    pgt_dir = os.path.join(config.PROJECT_BASE_DIR, "dataset", "test", domain, "pgt")
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{domain.lower()}.pth")
    
    if not os.path.exists(raw_dir) or not os.path.exists(pgt_dir):
        print(f"[ERROR] Directory paths not found for domain {domain}.")
        print(f"Checked Raw: {raw_dir}")
        print(f"Checked PGT: {pgt_dir}")
        return
        
    if not os.path.exists(checkpoint_path):
        print(f"[ERROR] Model checkpoint not found at {checkpoint_path}")
        print("Make sure you have trained the model and saved the .pth file.")
        return

    # 2. Load Model using PyTorch
    device = config.DEVICE
    model = RMAUNet().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    results = []
    file_list = [f for f in os.listdir(raw_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.tif'))]
    
    print(f"Found {len(file_list)} test images. Processing on {device}...")

    # 3. Process Images
    with torch.no_grad():
        for i, filename in enumerate(file_list):
            raw_path = os.path.join(raw_dir, filename)
            pgt_path = os.path.join(pgt_dir, filename)
            
            raw_img = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
            pgt_img = cv2.imread(pgt_path, cv2.IMREAD_GRAYSCALE)
            
            if raw_img is None or pgt_img is None:
                continue
                
            # Resize to standard config size (256x256) for inference
            raw_resized = cv2.resize(raw_img, config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            pgt_resized = cv2.resize(pgt_img, config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            
            # Tensor conversion [0.0 to 1.0]
            raw_tensor = torch.from_numpy(raw_resized).unsqueeze(0).unsqueeze(0).float().to(device) / 255.0
            
            # Run the AI Inference
            denoised_tensor, _ = model(raw_tensor)
            
            # Convert tensors back to numpy format for Metric Calculation
            denoised_np = denoised_tensor.squeeze().cpu().numpy()
            raw_np = raw_resized / 255.0
            pgt_np = pgt_resized / 255.0
            
            # Calculate standard metrics
            psnr_val = MetricCalculator.calculate_psnr(denoised_np, pgt_np)
            ssim_val = MetricCalculator.calculate_ssim(denoised_np, pgt_np)
            epi_val = MetricCalculator.calculate_epi(denoised_np, pgt_np)
            
            # Calculate Speckle metrics
            input_si = MetricCalculator.calculate_speckle_index(raw_np)
            output_si = MetricCalculator.calculate_speckle_index(denoised_np)
            ssi_val = MetricCalculator.calculate_ssi(denoised_np, raw_np)
            
            # Store results
            results.append({
                "filename": filename,
                "psnr": psnr_val,
                "ssim": ssim_val,
                "epi": epi_val,
                "input_si": input_si,
                "output_si": output_si,
                "ssi": ssi_val
            })
            
            # Print a progress indicator every 50 images
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(file_list)} images...")

    # 4. Save and Summarize
    if not results:
        print("No results generated. Check if images were loaded properly.")
        return
        
    df = pd.DataFrame(results)
    output_csv = os.path.join(config.PROJECT_BASE_DIR, f"evaluation_report_{domain.lower()}.csv")
    df.to_csv(output_csv, index=False)
    
    print("\n==========================================")
    print(f"   FULL DATASET EVALUATION: {domain}")
    print("==========================================")
    print(f"Average PSNR: {df['psnr'].mean():.2f} dB")
    print(f"Average SSIM: {df['ssim'].mean():.4f}")
    print(f"Average EPI:  {df['epi'].mean():.4f}")
    print(f"------------------------------------------")
    print(f"Avg Input SI:  {df['input_si'].mean():.4f}")
    print(f"Avg Output SI: {df['output_si'].mean():.4f}")
    print(f"Avg SSI:       {df['ssi'].mean():.4f}")
    print("==========================================")
    print(f"Detailed CSV report saved to: {output_csv}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Dataset Evaluation Harness")
    # Default is CAMUS, but you can pass --domain Nerve or --domain Thyroid later
    parser.add_argument("--domain", type=str, default="CAMUS", choices=["CAMUS", "Nerve", "Thyroid"])
    args = parser.parse_args()
    
    evaluate_full_dataset(args.domain)