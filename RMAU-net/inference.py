import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from model import RMAUNet
import config

def load_model(model_path, in_channels=1, out_channels=1):
    """Initializes the model and loads the weights securely."""
    device = config.DEVICE
    model = RMAUNet(in_channels=in_channels, out_channels=out_channels).to(device)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[ERROR] Could not find weights checkpoint at: {model_path}")
        
    print(f"[LOADER] Loading weights from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()
    return model, device

def run_inference(model, input_tensor, device):
    """Performs inference on a single tensor."""
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        output = model(input_tensor)
        if isinstance(output, tuple):
            result = output[0]  # Extract denoised clean image
        else:
            result = output
    return result

def process_images(model, device, input_dir, output_dir):
    """Reads images from input_dir, processes them, and saves side-by-side results."""
    if not os.path.exists(input_dir):
        print(f"[ERROR] Input directory '{input_dir}' not found.")
        return

    files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.tif'))]
    
    if len(files) == 0:
        print(f"[WARNING] No images found in {input_dir}.")
        return
        
    print(f"Starting inference on {len(files)} images...")
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in files:
        input_path = os.path.join(input_dir, filename)
        
        # 1. Load the noisy image
        img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        # Resize to standard config size
        img_resized = cv2.resize(img, config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        
        # 2. Preprocess to PyTorch Tensor [0.0, 1.0]
        img_tensor = torch.from_numpy(img_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
        
        # 3. Run Inference
        denoised_tensor = run_inference(model, img_tensor, device)
        
        # 4. Post-process back to OpenCV Numpy Image [0, 255]
        denoised_img = denoised_tensor.squeeze().cpu().numpy() * 255.0
        denoised_img = np.clip(denoised_img, 0, 255).astype(np.uint8)
        
        # 5. Create Side-by-Side Comparison
        combined = cv2.hconcat([img_resized, denoised_img])
        
        # 6. Save the Result
        save_path = os.path.join(output_dir, f"compare_{filename}")
        cv2.imwrite(save_path, combined)
        
    print(f"\n[SUCCESS] Finished! Results saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference Engine")
    parser.add_argument("--domain", type=str, default="Nerve", choices=["CAMUS", "Nerve", "Thyroid"])
    parser.add_argument("--finetuned", action="store_true", default=False)
    args = parser.parse_args()
    
    # 1. Determine checkpoint path
    checkpoint_filename = f"best_finetuned_{args.domain.lower()}.pth" if args.finetuned else f"best_model_{args.domain.lower()}.pth"
    model_path = os.path.join(config.CHECKPOINT_DIR, checkpoint_filename)
    
    # 2. Initialize Model
    model, device = load_model(model_path)
    
    # 3. Define paths dynamically based on domain
    input_dir = os.path.join(config.PROJECT_BASE_DIR, "dataset", "test", args.domain, "raw")
    output_dir = os.path.join(config.PROJECT_BASE_DIR, "denoised_output", args.domain)
    
    # 4. Process
    process_images(model, device, input_dir, output_dir)