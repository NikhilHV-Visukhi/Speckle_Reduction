import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from model import RMAUNet
from dataset import DomainUltrasoundDataset
from utils import UltrasoundCompositeLoss, MetricCalculator

class FineTuner:
    def __init__(self, target_domain: str, base_checkpoint: str):
        self.target_domain = target_domain
        self.device = config.DEVICE
        
        print("\n" + "="*50)
        print(f" INITIALIZING FINE-TUNING PIPELINE: {target_domain}")
        print("="*50)
        print(f"[SYSTEM] Active Hardware Device: {self.device}")
        if self.device.type == 'cpu':
            print("[WARNING] Running on CPU! Execution will be slow. Consider using a GPU if available.")
        
        # 1. Initialize RMAU-Net Architecture
        self.model = RMAUNet().to(self.device)
        
        # 2. Load Existing Trained Weights (Safety Check)
        if not os.path.exists(base_checkpoint):
            raise FileNotFoundError(
                f"[CRITICAL ERROR] Cannot find the base checkpoint file at: {base_checkpoint}\n"
                f"Please ensure you have trained the base model first or that the filename matches."
            )
            
        print(f"[LOADER] Loading weights from: {base_checkpoint}")
        checkpoint = torch.load(base_checkpoint, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[LOADER] Base weights successfully restored from validation epoch {checkpoint.get('epoch', 'N/A')}")
        
        # 3. Instantiate Loss Function (Custom Edge-Preserving Loss)
        self.criterion = UltrasoundCompositeLoss(
            charbonnier_eps=config.CHARBONNIER_EPS,
            w_charb=config.W_CHARBONNIER,
            w_ssim=config.W_SSIM,
            w_edge=config.W_EDGE,
            w_reg=config.W_REG
        ).to(self.device)
        
        print(f"[LOSS CONFIG] W_Charbonnier: {config.W_CHARBONNIER} | W_SSIM: {config.W_SSIM} | W_Edge: {config.W_EDGE} | W_Reg: {config.W_REG}")
        
        # 4. Adaptive Learning Rate Assignment
        # If config has already been scaled down to 1e-5, use it directly. Otherwise, safe-scale it.
        if config.LEARNING_RATE >= 1e-4:
            finetune_lr = config.LEARNING_RATE / 10.0
        else:
            finetune_lr = config.LEARNING_RATE
            
        print(f"[OPTIMIZER] Using Adam with Fine-Tuning Learning Rate: {finetune_lr:.2e}")
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=finetune_lr, 
            weight_decay=config.WEIGHT_DECAY
        )
        
        # 5. Initialize Dataset loaders
        train_dataset = DomainUltrasoundDataset(split='train', target_domain=target_domain)
        val_dataset = DomainUltrasoundDataset(split='val', target_domain=target_domain)
        
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=2, 
            pin_memory=(self.device.type == 'cuda')
        )
        self.val_loader = DataLoader(
            val_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=2, 
            pin_memory=(self.device.type == 'cuda')
        )
        
        self.finetune_epochs = config.EPOCHS
        
        # Setup files to log metrics history for analysis
        self.history_csv_path = os.path.join(config.PROJECT_BASE_DIR, f"finetune_history_{target_domain.lower()}.csv")
        self.history_records = []

    def train_epoch(self) -> float:
        self.model.train()
        running_loss = 0.0
        
        for i, (raw_batch, pgt_batch) in enumerate(self.train_loader):
            raw_batch, pgt_batch = raw_batch.to(self.device), pgt_batch.to(self.device)
            
            self.optimizer.zero_grad()
            denoised, noise = self.model(raw_batch)
            loss_dict = self.criterion(denoised, pgt_batch, noise)
            loss = loss_dict['loss']
            
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item() * raw_batch.size(0)
            
        return running_loss / len(self.train_loader.dataset)

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_psnr, all_ssim, all_epi = [], [], []
        
        with torch.no_grad():
            for raw_batch, pgt_batch in self.val_loader:
                raw_batch, pgt_batch = raw_batch.to(self.device), pgt_batch.to(self.device)
                denoised, noise = self.model(raw_batch)
                loss_dict = self.criterion(denoised, pgt_batch, noise)
                
                running_loss += loss_dict['loss'].item() * raw_batch.size(0)
                
                # Convert to NumPy vectors for standard validation metrics
                denoised_np = denoised.cpu().squeeze(1).numpy()
                pgt_np = pgt_batch.cpu().squeeze(1).numpy()
                
                for d_img, p_img in zip(denoised_np, pgt_np):
                    all_psnr.append(MetricCalculator.calculate_psnr(d_img, p_img))
                    all_ssim.append(MetricCalculator.calculate_ssim(d_img, p_img))
                    all_epi.append(MetricCalculator.calculate_epi(d_img, p_img))
                    
        return (running_loss / len(self.val_loader.dataset), 
                float(np.mean(all_psnr)), float(np.mean(all_ssim)), float(np.mean(all_epi)))

    def save_history(self):
        """Saves current training statistics to CSV for graphing."""
        df = pd.DataFrame(self.history_records)
        df.to_csv(self.history_csv_path, index=False)

    def run(self):
        print(f"\n==========================================")
        print(f"STARTING AGGRESSIVE FINE-TUNING FOR: {self.target_domain}")
        print(f"==========================================\n")
        
        best_ssim = 0.0
        
        for epoch in range(1, self.finetune_epochs + 1):
            start_time = time.time()
            
            # Run Train & Validation step
            train_loss = self.train_epoch()
            val_loss, val_psnr, val_ssim, val_epi = self.validate()
            
            epoch_duration = time.time() - start_time
            
            # Log metrics
            self.history_records.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_psnr": val_psnr,
                "val_ssim": val_ssim,
                "val_epi": val_epi
            })
            self.save_history()
            
            print(f"[FT Epoch {epoch:02d}/{self.finetune_epochs:02d}] ({epoch_duration:.1f}s) "
                  f"Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"PSNR: {val_psnr:.2f}dB | SSIM: {val_ssim:.4f} | EPI: {val_epi:.4f}")
            
            # If the current structural recovery is superior, save weights
            if val_ssim > best_ssim:
                best_ssim = val_ssim
                checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_finetuned_{self.target_domain.lower()}.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'best_ssim': best_ssim,
                    'domain': self.target_domain
                }, checkpoint_path)
                print(f"  [SAVED MODEL] New sharpest model saved to: {checkpoint_path}")
                
        print(f"\n[SUCCESS] Fine-tuning complete! Validation history logged to: {self.history_csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-Tune RMAU-Net for Aggressive Denoising & Sharpening")
    parser.add_argument("--domain", type=str, default="CAMUS")
    args = parser.parse_args()
    
    # Target the path of the model weights we want to optimize
    base_model_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{args.domain.lower()}.pth")
    
    tuner = FineTuner(target_domain=args.domain, base_checkpoint=base_model_path)
    tuner.run()