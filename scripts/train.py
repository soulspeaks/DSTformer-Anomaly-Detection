import torch
import yaml
import sys
import os

# Add src to Python path - FIXED IMPORT
current_dir = os.path.dirname(__file__)
src_path = os.path.join(current_dir, '..', 'src')
sys.path.append(src_path)

from data.ntu_loader import create_data_loaders

# Model selection with proper error handling
try:
    from models.predictive_memory_ae import PredictiveMemoryAE
    print("✅ Using PredictiveMemoryAE")
    Model = PredictiveMemoryAE
except Exception as e:
    print(f"⚠️ PredictiveMemoryAE failed: {e}")
    print("🔄 Falling back to SimplePredictiveAE")
    try:
        from models.simple_ae import SimplePredictiveAE
        Model = SimplePredictiveAE
    except:
        # Ultimate fallback - create a minimal model
        print("🔥 Creating minimal model as final fallback")
        import torch.nn as nn
        class MinimalAE(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.encoder = nn.Linear(75, 128)
                self.decoder = nn.Linear(128, 75)
                self.future_predictor = nn.Linear(128, 75)
                
            def forward(self, x):
                z = self.encoder(x)
                reconstruction = self.decoder(z)
                future_pred = self.future_predictor(z[:, -1:, :])
                mem_sim = torch.ones(x.shape[0], x.shape[1]) * 0.5
                return reconstruction, future_pred, mem_sim
        Model = MinimalAE

from training.trainer import AnomalyTrainer

def setup_gpu():
    """Setup GPU optimization"""
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cuda':
        print(f"🚀 Using GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        # Clear GPU memory
        torch.cuda.empty_cache()
    else:
        print("⚠️ Using CPU - GPU not detected!")
        
    return device

def main():
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup GPU
    device = setup_gpu()
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(config)
    print(f"📊 Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")
    
    # Initialize model
    model = Model(config).to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🧠 Trainable parameters: {total_params:,}")
    
    # Check GPU memory usage
    if device.type == 'cuda':
        memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
        print(f"💾 GPU Memory allocated: {memory_allocated:.2f} GB")
    
    # Initialize trainer
    trainer = AnomalyTrainer(config, model, train_loader, val_loader, device)
    
    # Start training
    print("🎯 Starting training...")
    trainer.train(50)  # Start with 5 epochs for testing

if __name__ == '__main__':
    main()