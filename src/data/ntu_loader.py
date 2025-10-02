import torch
import numpy as np
import os
import sys
from torch.utils.data import Dataset, DataLoader
import yaml
import glob

class NTUAnomalyDataset(Dataset):
    def __init__(self, config, split='train', transform=None):
        self.config = config
        self.split = split
        self.transform = transform
        self.seq_len = config['data']['seq_len']
        self.data_path = config['data']['data_path']
        
        # Load real NTU RGB+D data
        self.samples = self._load_ntu_data()
        
    def _load_ntu_data(self):
        """Load NTU RGB+D skeleton data with NaN prevention"""
        samples = []
        
        print(f"🔍 Looking for NTU RGB+D data in: {self.data_path}")
        
        # Look for skeleton files
        skeleton_files = glob.glob(os.path.join(self.data_path, "**/*.skeleton"), recursive=True)
        npy_files = glob.glob(os.path.join(self.data_path, "**/*.npy"), recursive=True)
        
        all_files = skeleton_files + npy_files
        
        if not all_files:
            print("❌ No skeleton files found. Using enhanced synthetic data...")
            return self._create_enhanced_dummy_data()
        
        print(f"✅ Found {len(all_files)} NTU skeleton files")
        
        # Load each skeleton file with robust error handling
        loaded_count = 0
        for file_path in all_files[:500]:  # Process more files for better data
            try:
                skeleton_data = self._load_skeleton_file(file_path)
                if skeleton_data is not None and len(skeleton_data) > 10:  # Minimum sequence length
                    # Clean and normalize the data
                    skeleton_data = self._clean_skeleton_data(skeleton_data)
                    
                    if skeleton_data is not None:
                        # Create sliding windows
                        windows = self._create_sliding_windows(skeleton_data)
                        
                        # Determine if normal or anomalous
                        is_anomalous = self._is_anomalous_ntu(file_path)
                        
                        for window in windows:
                            samples.append({
                                'skeleton': window,
                                'label': 1 if is_anomalous else 0,
                                'action': self._extract_ntu_action(file_path),
                                'file_path': file_path
                            })
                        loaded_count += 1
            except Exception as e:
                print(f"⚠️ Error loading {file_path}: {e}")
                continue
        
        if not samples:
            print("⚠️ No valid skeleton data loaded. Using synthetic data...")
            return self._create_enhanced_dummy_data()
        
        print(f"📊 Created {len(samples)} samples from {loaded_count} NTU files "
              f"({sum(s['label'] for s in samples)} anomalous)")
        return samples
    
    def _clean_skeleton_data(self, skeleton_data):
        """Clean and normalize skeleton data to prevent NaN"""
        try:
            # Remove NaN and infinite values
            skeleton_data = np.nan_to_num(skeleton_data, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Remove extreme outliers (beyond 3 standard deviations)
            mean = np.mean(skeleton_data, axis=(0, 1), keepdims=True)
            std = np.std(skeleton_data, axis=(0, 1), keepdims=True)
            std = np.maximum(std, 1e-8)  # Prevent division by zero
            
            # Clip extreme values
            skeleton_data = np.clip(skeleton_data, mean - 3*std, mean + 3*std)
            
            # Normalize to [-1, 1] range
            data_min = np.min(skeleton_data, axis=(0, 1), keepdims=True)
            data_max = np.max(skeleton_data, axis=(0, 1), keepdims=True)
            data_range = data_max - data_min
            data_range = np.maximum(data_range, 1e-8)  # Prevent division by zero
            
            skeleton_data = 2 * (skeleton_data - data_min) / data_range - 1
            
            # Final check for NaN/Inf
            if np.any(np.isnan(skeleton_data)) or np.any(np.isinf(skeleton_data)):
                print("⚠️ Data cleaning failed - still contains NaN/Inf")
                return None
                
            return skeleton_data.astype(np.float32)
            
        except Exception as e:
            print(f"⚠️ Data cleaning error: {e}")
            return None
    
    def _load_skeleton_file(self, file_path):
        """Load skeleton data with robust parsing"""
        try:
            if file_path.endswith('.skeleton'):
                return self._parse_skeleton_file(file_path)
            elif file_path.endswith('.npy'):
                data = np.load(file_path)
                # Ensure correct shape: [frames, 25, 3]
                if len(data.shape) == 3 and data.shape[1] == 25 and data.shape[2] == 3:
                    return data
                else:
                    return None
            else:
                return None
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def _parse_skeleton_file(self, file_path):
        """Parse NTU RGB+D .skeleton file format with error handling"""
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            frames = []
            i = 0
            max_frames = 300  # Limit frames to prevent memory issues
            
            while i < len(lines) and len(frames) < max_frames:
                line = lines[i].strip()
                if line.isdigit():  # Number of bodies in frame
                    body_count = int(line)
                    i += 1
                    
                    frame_joints = []
                    for body in range(body_count):
                        if i >= len(lines):
                            break
                        # Skip body info line (clipped edges, etc.)
                        i += 1
                        
                        # Read 25 joints for this body
                        body_joints = []
                        for joint in range(25):
                            if i >= len(lines):
                                break
                            joint_data = list(map(float, lines[i].strip().split()))
                            if len(joint_data) >= 3:  # x, y, z coordinates
                                # Use only first 3 coordinates (x, y, z)
                                body_joints.append(joint_data[:3])
                            i += 1
                        
                        if body_joints and len(body_joints) == 25:
                            frame_joints.append(body_joints)
                    
                    # Use first body's skeleton if multiple bodies present
                    if frame_joints:
                        frames.append(np.array(frame_joints[0], dtype=np.float32))
                
                i += 1
            
            return np.array(frames) if frames else None
            
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return None
    
    def _is_anomalous_ntu(self, file_path):
        """Determine if NTU action is anomalous"""
        filename = os.path.basename(file_path).upper()
        
        # Anomalous actions in NTU RGB+D
        anomalous_actions = [
            'A050', 'A051', 'A052', 'A053', 'A054', 'A055', 'A056', 'A057',  # Health issues
            'A058', 'A059', 'A060', 'A061', 'A062', 'A063', 'A064', 'A065',  # Falling, stumbling
        ]
        
        # Check if filename contains anomalous action codes
        for action in anomalous_actions:
            if action in filename:
                return True
        
        # Fallback: use filename patterns
        anomalous_keywords = ['FALL', 'STUMBLE', 'DIZZ', 'PAIN', 'NAUSEA', 'VOMIT']
        for keyword in anomalous_keywords:
            if keyword in filename:
                return True
        
        # Default: 15% chance for anomalous in validation split
        return self.split == 'val' and np.random.random() < 0.15
    
    def _extract_ntu_action(self, file_path):
        """Extract action name from NTU filename"""
        filename = os.path.basename(file_path).upper()
        
        # NTU RGB+D action mapping
        action_mapping = {
            'A001': 'drink water', 'A002': 'eat meal', 'A003': 'brush teeth', 
            'A004': 'brush hair', 'A005': 'drop', 'A006': 'pickup', 
            'A007': 'throw', 'A008': 'sitting down', 'A009': 'standing up',
            'A010': 'clapping', 'A011': 'reading', 'A012': 'writing',
            'A050': 'falling', 'A051': 'stumbling', 'A052': 'headache',
            'A053': 'chest pain', 'A054': 'back pain', 'A055': 'neck pain'
        }
        
        # Try to find action code in filename
        for action_code, action_name in action_mapping.items():
            if action_code in filename:
                return action_name
        
        return 'unknown'
    
    def _create_sliding_windows(self, sequence):
        """Create overlapping temporal windows"""
        windows = []
        seq_length = sequence.shape[0]
        
        if seq_length < self.seq_len:
            # Pad short sequences
            padded = np.zeros((self.seq_len, sequence.shape[1], sequence.shape[2]))
            padded[:seq_length] = sequence
            windows.append(padded)
        else:
            # Create sliding windows
            stride = max(1, int(self.seq_len * (1 - self.config['data']['overlap'])))
            for start_idx in range(0, seq_length - self.seq_len + 1, stride):
                end_idx = start_idx + self.seq_len
                window = sequence[start_idx:end_idx]
                windows.append(window)
        
        return windows
    
    def _create_enhanced_dummy_data(self):
        """Create clean synthetic data as fallback"""
        samples = []
        num_samples = 300 if self.split == 'train' else 100
        
        for i in range(num_samples):
            if i < num_samples * 0.85:  # 85% normal
                skeleton_seq = self._create_normal_skeleton()
                label = 0
                action = np.random.choice(['walking', 'sitting', 'standing', 'drinking'])
            else:  # 15% anomalous
                skeleton_seq = self._create_anomalous_skeleton()
                label = 1
                action = np.random.choice(['falling', 'stumbling', 'chest pain'])
            
            samples.append({
                'skeleton': skeleton_seq,
                'label': label,
                'action': action
            })
        
        print(f"📊 Created {len(samples)} clean synthetic samples")
        return samples
    
    def _create_normal_skeleton(self):
        """Create clean normal skeleton sequences"""
        seq_len = self.seq_len
        
        # Stable base pose
        base_pose = np.random.normal(0, 0.1, (25, 3)).astype(np.float32)
        
        sequence = []
        for t in range(seq_len):
            # Smooth temporal variation
            time_factor = np.sin(t * 0.05) * 0.05
            pose = base_pose + np.random.normal(0, 0.01, base_pose.shape)
            
            # Add gentle motion
            pose[:, 0] += time_factor  # x movement
            pose[:, 1] += np.sin(t * 0.1) * 0.02  # y movement
            
            sequence.append(pose)
        
        return np.array(sequence, dtype=np.float32)
    
    def _create_anomalous_skeleton(self):
        """Create clean anomalous skeleton sequences"""
        seq_len = self.seq_len
        sequence = []
        
        for t in range(seq_len):
            if t < seq_len // 2:
                # Normal motion first half
                pose = np.random.normal(0, 0.1, (25, 3)).astype(np.float32)
                pose[:, 0] += np.sin(t * 0.05) * 0.05
            else:
                # Anomalous motion second half (falling)
                pose = np.random.normal(0, 0.3, (25, 3)).astype(np.float32)
                pose[:, 1] -= 0.5  # Falling down
                pose[:, 0] += np.random.normal(0, 0.2, 25)  # Uncontrolled movement
            
            sequence.append(pose)
        
        return np.array(sequence, dtype=np.float32)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        skeleton = torch.FloatTensor(sample['skeleton'])
        
        if self.transform:
            skeleton = self.transform(skeleton)
            
        return {
            'skeleton': skeleton,
            'label': sample['label'],
            'action': sample['action']
        }

def create_data_loaders(config):
    train_dataset = NTUAnomalyDataset(config, split='train')
    val_dataset = NTUAnomalyDataset(config, split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader