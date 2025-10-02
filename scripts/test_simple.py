import torch
import torch.nn as nn
import numpy as np
import os
import sys

# Add src to path
current_dir = os.path.dirname(__file__)
src_path = os.path.join(current_dir, '..', 'src')
sys.path.append(src_path)

def test_basic_functionality():
    print("🧪 Testing basic functionality...")
    
    # Test 1: GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ Device: {device}")
    
    if device.type == 'cuda':
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✅ CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Test 2: Basic tensor operations on GPU
    x = torch.randn(32, 64, 75).to(device)  # [batch, seq_len, features]
    y = torch.randn(32, 64, 75).to(device)
    
    # Simple model test
    class SimpleAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(75, 128)
            self.decoder = nn.Linear(128, 75)
            
        def forward(self, x):
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded
    
    model = SimpleAE().to(device)
    output = model(x)
    loss = nn.MSELoss()(output, y)
    
    print(f"✅ Model forward pass: {output.shape}")
    print(f"✅ Loss computation: {loss.item():.4f}")
    
    # Test 3: Backward pass
    loss.backward()
    print("✅ Backward pass successful")
    
    print("🎉 All basic tests passed! Your GPU setup is working correctly.")

if __name__ == '__main__':
    test_basic_functionality()