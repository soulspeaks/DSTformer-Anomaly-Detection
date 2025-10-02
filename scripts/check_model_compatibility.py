import torch
import yaml
import sys
import os

# Add src to path
current_dir = os.path.dirname(__file__)
src_path = os.path.join(current_dir, '..', 'src')
sys.path.append(src_path)

from data.ntu_loader import create_data_loaders
from models.predictive_memory_ae import PredictiveMemoryAE

def check_compatibility():
    """Check if model and data shapes are compatible"""
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create data loader to check data shape
    train_loader, _ = create_data_loaders(config)
    
    # Get a sample batch
    sample_batch = next(iter(train_loader))
    skeletons = sample_batch['skeleton']
    batch_size, seq_len, num_joints, joint_dim = skeletons.shape
    
    actual_input_dim = num_joints * joint_dim
    config_input_dim = config['model']['input_dim']
    
    print(f"🔍 Model Compatibility Check:")
    print(f"📊 Data shape: {skeletons.shape}")
    print(f"📐 Actual input dimension: {actual_input_dim} (joints: {num_joints} × dim: {joint_dim})")
    print(f"⚙️  Config input dimension: {config_input_dim}")
    
    if actual_input_dim == config_input_dim:
        print("✅ Model and data are compatible!")
        
        # Test forward pass
        model = PredictiveMemoryAE(config).to(device)
        skeletons_flat = skeletons.reshape(batch_size, seq_len, -1).to(device)
        
        with torch.no_grad():
            reconstruction, future_pred, mem_sim = model(skeletons_flat)
            print(f"✅ Forward pass successful!")
            print(f"📊 Reconstruction shape: {reconstruction.shape}")
            print(f"📊 Future prediction shape: {future_pred.shape}")
            print(f"📊 Memory similarity shape: {mem_sim.shape}")
    else:
        print(f"❌ Shape mismatch! Update config input_dim to {actual_input_dim}")
        print(f"💡 Solution: Change 'input_dim' in config to {actual_input_dim}")

if __name__ == '__main__':
    check_compatibility()