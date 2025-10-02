import torch
import yaml
import sys
import os
import numpy as np

# Add src to path
current_dir = os.path.dirname(__file__)
src_path = os.path.join(current_dir, '..', 'src')
sys.path.append(src_path)

from data.ntu_loader import create_data_loaders
from models.predictive_memory_ae import PredictiveMemoryAE
from evaluation.anomaly_scorer import evaluate_anomaly_detection

def main():
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Using device: {device}")
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(config)
    print(f"📊 Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
    
    # Load trained model
    model = PredictiveMemoryAE(config).to(device)
    
    checkpoint_path = './checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded trained model from epoch {checkpoint['epoch']}")
        print(f"📊 Best validation loss: {checkpoint['val_loss']:.4f}")
    else:
        print("❌ No trained model found. Please run training first.")
        return
    
    # Evaluate anomaly detection
    scores, labels, metric = evaluate_anomaly_detection(model, train_loader, test_loader, config, device)
    
    # Save results
    os.makedirs('./results', exist_ok=True)
    np.save('./results/anomaly_scores.npy', scores)
    np.save('./results/anomaly_labels.npy', labels)
    
    print(f"\n💾 Results saved to ./results/")
    print(f"🎯 Final metric: {metric:.4f}")

if __name__ == '__main__':
    main()