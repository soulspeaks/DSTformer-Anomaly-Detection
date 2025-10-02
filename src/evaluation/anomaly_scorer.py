import torch
import numpy as np
from tqdm import tqdm
import os

try:
    from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
    SKLEARN_AVAILABLE = True
except ImportError:
    print("⚠️ scikit-learn not available. Install with: pip install scikit-learn")
    SKLEARN_AVAILABLE = False

class AnomalyScorer:
    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self.model.eval()
        self.seq_len = config['data']['seq_len']
        
    def compute_anomaly_scores(self, dataloader):
        """Compute comprehensive anomaly scores"""
        all_scores = []
        all_labels = []
        all_actions = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Computing anomaly scores"):
                skeletons = batch['skeleton'].to(self.device)
                labels = batch['label'].cpu().numpy()
                actions = batch['action']
                
                batch_size, seq_len, num_joints, joint_dim = skeletons.shape
                skeletons_flat = skeletons.reshape(batch_size, seq_len, -1)
                
                # Get model outputs
                reconstruction, future_pred, mem_sim = self.model(skeletons_flat)
                
                # Compute multiple anomaly scores
                rec_scores = self._reconstruction_score(skeletons_flat, reconstruction)
                mem_scores = self._memory_score(mem_sim)
                temporal_scores = self._temporal_consistency_score(reconstruction)
                
                # Combine scores with learned weights
                combined_scores = (0.5 * rec_scores + 0.4 * mem_scores + 0.1 * temporal_scores)
                
                all_scores.extend(combined_scores.cpu().numpy())
                all_labels.extend(labels)
                all_actions.extend(actions)
        
        return np.array(all_scores), np.array(all_labels), all_actions
    
    def _reconstruction_score(self, x, x_recon):
        """Enhanced reconstruction-based anomaly score"""
        # Per-frame MSE with joint weighting
        mse_per_frame = torch.mean((x - x_recon) ** 2, dim=-1)  # [batch_size, seq_len]
        
        # Focus on frames with highest error (anomalies are often brief)
        topk_errors = torch.topk(mse_per_frame, k=self.seq_len//4, dim=1)[0]
        return torch.mean(topk_errors, dim=1)
    
    def _memory_score(self, mem_sim):
        """Memory-based anomaly score"""
        # Use minimum similarity (anomalies struggle to find good memories)
        min_similarity = torch.min(mem_sim, dim=1)[0]
        return 1.0 - min_similarity
    
    def _temporal_consistency_score(self, x_recon):
        """Temporal consistency anomaly score"""
        if x_recon.shape[1] < 2:
            return torch.zeros(x_recon.shape[0], device=x_recon.device)
        
        # Compute acceleration (second derivative)
        velocity = x_recon[:, 1:] - x_recon[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        
        # Anomalies often have abrupt motion changes
        return torch.mean(acceleration ** 2, dim=(1, 2))

def evaluate_anomaly_detection(model, train_loader, test_loader, config, device):
    """Comprehensive evaluation pipeline"""
    scorer = AnomalyScorer(model, config, device)
    
    print("📊 Comprehensive Anomaly Detection Evaluation")
    print("=" * 50)
    
    # Get scores
    normal_scores, normal_labels, _ = scorer.compute_anomaly_scores(train_loader)
    test_scores, test_labels, test_actions = scorer.compute_anomaly_scores(test_loader)
    
    # Calculate metrics if sklearn is available
    if SKLEARN_AVAILABLE:
        auc_score = roc_auc_score(test_labels, test_scores)
        
        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(test_labels, test_scores)
        pr_auc = auc(recall, precision)
        
        # Best F1-score
        best_f1 = 0
        best_threshold = 0
        for threshold in np.linspace(test_scores.min(), test_scores.max(), 100):
            predictions = test_scores > threshold
            tp = np.sum((predictions == 1) & (test_labels == 1))
            fp = np.sum((predictions == 1) & (test_labels == 0))
            fn = np.sum((predictions == 0) & (test_labels == 1))
            
            if tp + fp > 0 and tp + fn > 0:
                precision_val = tp / (tp + fp)
                recall_val = tp / (tp + fn)
                f1 = 2 * precision_val * recall_val / (precision_val + recall_val) if (precision_val + recall_val) > 0 else 0
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
        
        print(f"📈 ROC-AUC Score: {auc_score:.4f}")
        print(f"🎯 Precision-Recall AUC: {pr_auc:.4f}")
        print(f"🏆 Best F1-Score: {best_f1:.4f}")
        print(f"🔧 Optimal Threshold: {best_threshold:.4f}")
    else:
        print("⚠️ Advanced metrics unavailable. Install scikit-learn for ROC-AUC, PR-AUC, and F1 scores.")
        # Simple accuracy calculation
        threshold = normal_scores.mean() + 2 * normal_scores.std()
        predictions = test_scores > threshold
        accuracy = (predictions == test_labels).mean()
        print(f"📈 Detection Accuracy: {accuracy:.4f}")
        print(f"🔧 Threshold: {threshold:.4f}")
    
    print(f"📊 Normal scores - Mean: {normal_scores.mean():.4f} ± {normal_scores.std():.4f}")
    print(f"📊 Test scores - Mean: {test_scores.mean():.4f} ± {test_scores.std():.4f}")
    print(f"🎯 Anomaly ratio: {test_labels.mean():.2%}")
    
    # Per-action analysis
    unique_actions = list(set(test_actions))
    print(f"\n🔍 Per-action analysis:")
    for action in unique_actions:
        action_mask = [a == action for a in test_actions]
        action_scores = test_scores[action_mask]
        action_labels = test_labels[action_mask]
        if len(action_scores) > 0:
            normal_mean = action_scores[action_labels == 0].mean() if np.sum(action_labels == 0) > 0 else 0
            anomaly_mean = action_scores[action_labels == 1].mean() if np.sum(action_labels == 1) > 0 else 0
            print(f"  {action:12} - Normal: {normal_mean:.4f}, Anomaly: {anomaly_mean:.4f}")
    
    # Return basic metrics if sklearn not available
    if not SKLEARN_AVAILABLE:
        threshold = normal_scores.mean() + 2 * normal_scores.std()
        predictions = test_scores > threshold
        accuracy = (predictions == test_labels).mean()
        return test_scores, test_labels, accuracy
    
    return test_scores, test_labels, auc_score