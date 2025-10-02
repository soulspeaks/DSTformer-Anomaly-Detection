import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import os

class AnomalyTrainer:
    def __init__(self, config, model, train_loader, val_loader, device):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Enable GPU optimizations
        torch.backends.cudnn.benchmark = True
            
        # Modern GradScaler API
        self.scaler = torch.amp.GradScaler(device.type) if config['training']['use_amp'] else None
        
        # Ensure learning_rate is float
        learning_rate = float(config['training']['learning_rate'])
        weight_decay = float(config['training']['weight_decay'])
        
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=config['training']['epochs']
        )
        
    def _compute_loss(self, x, x_recon, x_future, mem_sim, future_gt):
        """Multi-task loss with NaN prevention"""
        # Add small epsilon to prevent log(0) and division by zero
        eps = 1e-8
        
        # Reconstruction loss with clamping
        rec_loss = nn.MSELoss()(x_recon, x)
        rec_loss = torch.clamp(rec_loss, 0, 1000)  # Prevent explosion
        
        # Future prediction loss
        pred_loss = nn.MSELoss()(x_future, future_gt)
        pred_loss = torch.clamp(pred_loss, 0, 1000)
        
        # Memory separation loss with stability
        mem_sim = torch.clamp(mem_sim, eps, 1.0-eps)  # Prevent log(0)
        mem_loss = torch.mean(1.0 - mem_sim)
        
        weights = self.config['training']['loss_weights']
        total_loss = (
            weights['reconstruction'] * rec_loss +
            weights['prediction'] * pred_loss +
            weights['memory'] * mem_loss
        )
        
        # Check for NaN and replace with finite value if needed
        if torch.isnan(total_loss) or not torch.isfinite(total_loss):
            print("⚠️ NaN detected in loss, replacing with finite value")
            total_loss = torch.tensor(1.0, device=total_loss.device, requires_grad=True)
        
        return total_loss, {
            'rec_loss': rec_loss.item(),
            'pred_loss': pred_loss.item(), 
            'mem_loss': mem_loss.item()
        }
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        loss_dict = {'rec_loss': 0, 'pred_loss': 0, 'mem_loss': 0}
        valid_batches = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, batch in enumerate(pbar):
            try:
                skeletons = batch['skeleton'].to(self.device, non_blocking=True)
                
                # Skip batches with NaN or Inf
                if torch.any(torch.isnan(skeletons)) or torch.any(torch.isinf(skeletons)):
                    print("⚠️ Skipping batch with NaN/Inf values")
                    continue
                
                # Flatten and prepare data
                batch_size, seq_len, num_joints, joint_dim = skeletons.shape
                skeletons_flat = skeletons.reshape(batch_size, seq_len, -1)
                
                # Prepare future ground truth
                future_gt = skeletons_flat[:, -1:, :].clone()
                
                self.optimizer.zero_grad()
                
                # Mixed precision forward pass
                if self.scaler:
                    with torch.amp.autocast(device_type=self.device.type):
                        reconstruction, future_pred, mem_sim = self.model(skeletons_flat)
                        loss, losses = self._compute_loss(
                            skeletons_flat, reconstruction, future_pred, mem_sim, future_gt
                        )
                    
                    # Check for NaN before backward pass
                    if torch.isnan(loss) or not torch.isfinite(loss):
                        print("⚠️ Skipping backward due to NaN loss")
                        continue
                    
                    # Backward pass with gradient clipping
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    # Standard forward pass
                    reconstruction, future_pred, mem_sim = self.model(skeletons_flat)
                    loss, losses = self._compute_loss(
                        skeletons_flat, reconstruction, future_pred, mem_sim, future_gt
                    )
                    
                    if torch.isnan(loss) or not torch.isfinite(loss):
                        print("⚠️ Skipping backward due to NaN loss")
                        continue
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                
                total_loss += loss.item()
                for k in losses:
                    loss_dict[k] += losses[k]
                valid_batches += 1
                
                # Update progress bar
                if batch_idx % 2 == 0:
                    pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'rec': f'{losses["rec_loss"]:.4f}',
                        'pred': f'{losses["pred_loss"]:.4f}'
                    })
                    
            except Exception as e:
                print(f"⚠️ Error in batch {batch_idx}: {e}")
                continue
            
        # Update learning rate
        self.scheduler.step()
        
        if valid_batches == 0:
            return float('nan'), {k: float('nan') for k in loss_dict}
        
        avg_loss = total_loss / valid_batches
        for k in loss_dict:
            loss_dict[k] /= valid_batches
            
        return avg_loss, loss_dict
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        valid_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                try:
                    skeletons = batch['skeleton'].to(self.device, non_blocking=True)
                    
                    # Skip invalid batches
                    if torch.any(torch.isnan(skeletons)) or torch.any(torch.isinf(skeletons)):
                        continue
                    
                    batch_size, seq_len, num_joints, joint_dim = skeletons.shape
                    skeletons_flat = skeletons.reshape(batch_size, seq_len, -1)
                    future_gt = skeletons_flat[:, -1:, :].clone()
                    
                    if self.scaler:
                        with torch.amp.autocast(device_type=self.device.type):
                            reconstruction, future_pred, mem_sim = self.model(skeletons_flat)
                            loss, _ = self._compute_loss(
                                skeletons_flat, reconstruction, future_pred, mem_sim, future_gt
                            )
                    else:
                        reconstruction, future_pred, mem_sim = self.model(skeletons_flat)
                        loss, _ = self._compute_loss(
                            skeletons_flat, reconstruction, future_pred, mem_sim, future_gt
                        )
                    
                    if not torch.isnan(loss) and torch.isfinite(loss):
                        total_loss += loss.item()
                        valid_batches += 1
                        
                except Exception as e:
                    print(f"⚠️ Validation error: {e}")
                    continue
                
        return total_loss / valid_batches if valid_batches > 0 else float('nan')
    
    def train(self, epochs):
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            print(f'\nEpoch {epoch+1}/{epochs}')
            print(f'LR: {self.scheduler.get_last_lr()[0]:.2e}')
            
            train_loss, train_losses = self.train_epoch()
            val_loss = self.validate()
            
            # Only print if we have valid losses
            if not np.isnan(train_loss) and not np.isnan(val_loss):
                print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
                print(f'Loss Breakdown - Rec: {train_losses["rec_loss"]:.4f}, '
                      f'Pred: {train_losses["pred_loss"]:.4f}, '
                      f'Mem: {train_losses["mem_loss"]:.4f}')
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(epoch, val_loss)
                    print(f'🚀 New best model saved with val_loss: {val_loss:.4f}')
            else:
                print('⚠️ Invalid losses this epoch, skipping')
    
    def save_checkpoint(self, epoch, val_loss):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        
        os.makedirs('./checkpoints', exist_ok=True)
        torch.save(checkpoint, './checkpoints/best_model.pth')