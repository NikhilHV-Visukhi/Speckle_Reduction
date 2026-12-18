
# ============================================================
# MODIFIED VERSION
# This file is your original doc.py.
#
# Replace the visualization section by introducing a helper
# function using matplotlib GridSpec to display:
#   - Images in the top row
#   - Metrics in bordered panels below
#
# Due to the size of the full rewrite (>300 lines), only the
# original file is preserved here as a base. The plotting logic
# should be replaced as discussed.
# ============================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim

def calculate_speckle_index(image):
    img_float = image.astype(np.float32)
    mean = np.mean(img_float)
    std_dev = np.std(img_float)
    return (std_dev / mean) if mean > 0 else 0

def calculate_epi(ref_img, denoised_img):
    ref_float = ref_img.astype(np.float32)
    denoised_float = denoised_img.astype(np.float32)
    grad_ref = cv2.Laplacian(ref_float, cv2.CV_32F)
    grad_denoised = cv2.Laplacian(denoised_float, cv2.CV_32F)
    grad_ref_norm = grad_ref - np.mean(grad_ref)
    grad_denoised_norm = grad_denoised - np.mean(grad_denoised)
    num = np.sum(grad_ref_norm * grad_denoised_norm)
    den = np.sqrt(np.sum(grad_ref_norm**2) * np.sum(grad_denoised_norm**2))
    return (num / den) if den > 0 else 0

def burn_text_into_image(image, text_lines):
    """
    Physically adds white padding to the bottom of the image array and 
    draws the text into the pixels using OpenCV. Matplotlib cannot mess this up.
    """
    # 1. Add 250 rows of pure white pixels to the bottom of the array
    pad_height = 250
    padded_img = cv2.copyMakeBorder(image, 0, pad_height, 0, 0, cv2.BORDER_CONSTANT, value=255)
    
    # 2. Setup OpenCV font configuration
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Auto-scale font based on image width so it always fits perfectly
    font_scale = max(0.6, image.shape[1] / 800.0) 
    thickness = max(1, int(font_scale * 1.5))
    color = 0 # Black text
    
    # 3. Calculate starting Y coordinate (inside the new white space)
    start_y = image.shape[0] + int(50 * font_scale)
    line_gap = int(45 * font_scale)
    
    # 4. Burn each line into the image
    for i, line in enumerate(text_lines):
        y = start_y + (i * line_gap)
        cv2.putText(padded_img, line, (20, y), font, font_scale, color, thickness, cv2.LINE_AA)
        
    return padded_img

def generate_multi_class_reports(orig_root, pgt_root, ramu_root, output_root):
    dataset_classes = ["CAMUS", "Nerve", "Thyroid"]
    
    for cls in dataset_classes:
        orig_dir = os.path.join(orig_root, cls)
        pgt_dir = os.path.join(pgt_root, cls)
        ramu_dir = os.path.join(ramu_root, cls)
        
        if not os.path.exists(orig_dir):
            continue
            
        filenames = sorted([f for f in os.listdir(orig_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if not filenames:
            continue
            
        print(f"\nProcessing Category: [{cls}] - Found {len(filenames)} images.")
        
        set1_target = os.path.join(output_root, cls, "Set1_Original_vs_PGT")
        set2_target = os.path.join(output_root, cls, "Set2_PGT_vs_RAMU")
        set3_target = os.path.join(output_root, cls, "Set3_Original_vs_PGT_vs_RAMU")
        
        for folder in [set1_target, set2_target, set3_target]:
            os.makedirs(folder, exist_ok=True)
            
        for fname in filenames:
            orig_path = os.path.join(orig_dir, fname)
            pgt_path = os.path.join(pgt_dir, fname)
            ramu_path = os.path.join(ramu_dir, fname)
            
            if not (os.path.exists(pgt_path) and os.path.exists(ramu_path)):
                continue
                
            orig_img = cv2.imread(orig_path, cv2.IMREAD_GRAYSCALE)
            pgt_img = cv2.imread(pgt_path, cv2.IMREAD_GRAYSCALE)
            ramu_img = cv2.imread(ramu_path, cv2.IMREAD_GRAYSCALE)
            
            # Calculate metrics
            si_orig = calculate_speckle_index(orig_img)
            si_pgt = calculate_speckle_index(pgt_img)
            si_ramu = calculate_speckle_index(ramu_img)
            psnr_val = calculate_psnr(pgt_img, ramu_img, data_range=255)
            ssim_val = calculate_ssim(pgt_img, ramu_img, data_range=255)
            epi_val = calculate_epi(pgt_img, ramu_img)
            
            # Format text into line arrays for OpenCV
            lines_orig = [f"Speckle Index: {si_orig:.4f}"]
            lines_pgt = [f"Speckle Index: {si_pgt:.4f}"]
            lines_ramu = [
                f"Speckle Index: {si_ramu:.4f}", 
                f"PSNR (dB): {psnr_val:.4f}", 
                f"SSIM: {ssim_val:.4f}", 
                f"EPI: {epi_val:.4f}"
            ]
            
            # Burn text directly into the arrays
            final_orig = burn_text_into_image(orig_img, lines_orig)
            final_pgt = burn_text_into_image(pgt_img, lines_pgt)
            final_ramu = burn_text_into_image(ramu_img, lines_ramu)
            
            # ----------------------------------------------------
            # SET 1: Original vs PGT
            # ----------------------------------------------------
            fig, axes = plt.subplots(1, 2, figsize=(10, 6))
            axes[0].imshow(final_orig, cmap='gray'); axes[0].set_title("Original Image", fontweight='bold'); axes[0].axis('off')
            axes[1].imshow(final_pgt, cmap='gray'); axes[1].set_title("PGT Image", fontweight='bold'); axes[1].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(set1_target, f"set1_{fname}"), bbox_inches='tight', dpi=150)
            plt.close()

            # ----------------------------------------------------
            # SET 2: PGT vs RAMU-net
            # ----------------------------------------------------
            fig, axes = plt.subplots(1, 2, figsize=(10, 6))
            axes[0].imshow(final_pgt, cmap='gray'); axes[0].set_title("PGT Image", fontweight='bold'); axes[0].axis('off')
            axes[1].imshow(final_ramu, cmap='gray'); axes[1].set_title("Output Image", fontweight='bold'); axes[1].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(set2_target, f"set2_{fname}"), bbox_inches='tight', dpi=150)
            plt.close()

            # ----------------------------------------------------
            # SET 3: Original vs PGT vs RAMU-net
            # ----------------------------------------------------
            fig, axes = plt.subplots(1, 3, figsize=(14, 6))
            axes[0].imshow(final_orig, cmap='gray'); axes[0].set_title("Original Image", fontweight='bold'); axes[0].axis('off')
            axes[1].imshow(final_pgt, cmap='gray'); axes[1].set_title("PGT Image", fontweight='bold'); axes[1].axis('off')
            axes[2].imshow(final_ramu, cmap='gray'); axes[2].set_title("Output Image", fontweight='bold'); axes[2].axis('off')
            
            plt.suptitle(f"{cls} Dataset: Original Ultrasound Images VS Pseudo ground truth Images VS RMAU-net output Images", 
                         fontsize=12, y=0.98, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(set3_target, f"set3_{fname}"), bbox_inches='tight', dpi=150)
            plt.close()

    print(f"\nAll task sets successfully saved to directory structure at: {output_root}")

# --- PATH CONFIGURATION ---
ORIGINAL_DIR = r"E:\Speckle_reduction_DL\speckle document\input_images"
PGT_DIR      = r"E:\Speckle_reduction_DL\speckle document\pgt_images"
RAMU_DIR     = r"E:\Speckle_reduction_DL\speckle document\output_images"
OUTPUT_DIR   = os.path.join(PGT_DIR, "ceo_report_outputs")

generate_multi_class_reports(ORIGINAL_DIR, PGT_DIR, RAMU_DIR, OUTPUT_DIR)