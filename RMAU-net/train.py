import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import config
from model import RMAUNet
from dataset import DomainUltrasoundDataset
from utils import UltrasoundCompositeLoss, MetricCalculator

# =====================================================================
# TRAINING ENGINE
# =====================================================================

class ModelTrainer:
    def __init__(self, target_domain: str):
        self.target_domain = target_domain
        self.device = config.DEVICE
        
        # Instantiate architectural pipeline modules
        self.model = RMAUNet().to(self.device)
        self.criterion = UltrasoundCompositeLoss(
            charbonnier_eps=config.CHARBONNIER_EPS,
            w_charb=config.W_CHARBONNIER,
            w_ssim=config.W_SSIM,
            w_edge=config.W_EDGE,
            w_reg=config.W_REG
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config.EPOCHS)
        
        # Datasets
        train_dataset = DomainUltrasoundDataset(split='train', target_domain=target_domain)
        val_dataset = DomainUltrasoundDataset(split='val', target_domain=target_domain)
        
        self.train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
        )

    def train_epoch(self) -> float:
        self.model.train()
        running_loss = 0.0
        for raw_batch, pgt_batch in self.train_loader:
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
                
                # Metrics evaluation
                denoised_np = denoised.cpu().squeeze(1).numpy()
                pgt_np = pgt_batch.cpu().squeeze(1).numpy()
                for d_img, p_img in zip(denoised_np, pgt_np):
                    all_psnr.append(MetricCalculator.calculate_psnr(d_img, p_img))
                    all_ssim.append(MetricCalculator.calculate_ssim(d_img, p_img))
                    all_epi.append(MetricCalculator.calculate_epi(d_img, p_img))
                    
        return (running_loss / len(self.val_loader.dataset), 
                float(np.mean(all_psnr)), float(np.mean(all_ssim)), float(np.mean(all_epi)))

    def run(self):
        print(f"\n==========================================")
        print(f"STARTING MODEL TRAINING FOR DOMAIN: {self.target_domain}")
        print(f"Device: {self.device} | Epochs: {config.EPOCHS}")
        print(f"==========================================\n")
        
        best_ssim = 0.0
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        
        for epoch in range(1, config.EPOCHS + 1):
            train_loss = self.train_epoch()
            val_loss, val_psnr, val_ssim, val_epi = self.validate()
            self.scheduler.step()
            
            print(f"[Epoch {epoch:02d}/{config.EPOCHS:02d}] "
                  f"Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"PSNR: {val_psnr:.2f}dB | SSIM: {val_ssim:.4f} | EPI: {val_epi:.4f}")
            
            if val_ssim > best_ssim:
                best_ssim = val_ssim
                checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"best_model_{self.target_domain.lower()}.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'best_ssim': best_ssim,
                    'domain': self.target_domain
                }, checkpoint_path)
                print(f"  [SAVED] New best validation checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consensus-Target RMAU-Net Training Entrypoint")
    parser.add_argument("--domain", type=str, default="Nerve", choices=["CAMUS", "Nerve", "Thyroid"],
                        help="Anatomical domain to train (Option B independent runs)")
    args = parser.parse_args()
    
    trainer = ModelTrainer(target_domain=args.domain)
    trainer.run()