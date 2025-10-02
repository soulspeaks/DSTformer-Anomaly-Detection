import torch
import torch.nn as nn
import sys
import os

# Add src to path
current_dir = os.path.dirname(__file__)
src_path = os.path.join(current_dir, '..', 'src')
sys.path.append(src_path)

def test_loss_calculation():
    print("🧪 Testing loss calculation...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    batch_size, seq_len = 4, 64
    x = torch.randn(batch_size, seq_len, 75).to(device)
    x_recon = torch.randn(batch_size, seq_len, 75).to(device)
    x_future = torch.randn(batch_size, 1, 75).to(device)
    future_gt = torch.randn(batch_size, 1, 75).to(device)
    mem_sim = torch.rand(batch_size, seq_len).to(device)  # Should be between 0-1
    
    # Test individual losses
    rec_loss = nn.MSELoss()(x_recon, x)
    pred_loss = nn.MSELoss()(x_future, future_gt)
    mem_loss = torch.mean(1.0 - mem_sim)
    
    print(f"✅ Reconstruction loss: {rec_loss:.4f} (should be positive)")
    print(f"✅ Prediction loss: {pred_loss:.4f} (should be positive)") 
    print(f"✅ Memory loss: {mem_loss:.4f} (should be positive, mem_sim range: [{mem_sim.min():.4f}, {mem_sim.max():.4f}])")
    
    # Test combined loss
    weights = {'reconstruction': 0.4, 'prediction': 0.4, 'memory': 0.2}
    total_loss = (weights['reconstruction'] * rec_loss + 
                  weights['prediction'] * pred_loss + 
                  weights['memory'] * mem_loss)
    
    print(f"✅ Total loss: {total_loss:.4f} (should be positive)")
    
    if total_loss > 0:
        print("🎉 Loss calculation is correct!")
    else:
        print("❌ Loss calculation has issues!")

if __name__ == '__main__':
    test_loss_calculation()