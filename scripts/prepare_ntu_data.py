import numpy as np
import os
import sys

def create_ntu_anomaly_split():
    """Create normal/anomaly splits for NTU RGB+D"""
    print("📁 Preparing NTU RGB+D anomaly detection dataset...")
    
    # This will be filled when we integrate real NTU data
    # For now, create placeholder structure
    normal_actions = ['walking', 'sitting', 'standing', 'drinking']
    anomalous_actions = ['falling', 'jumping', 'punching', 'lying down']
    
    print(f"Normal actions: {normal_actions}")
    print(f"Anomalous actions: {anomalous_actions}")
    print("✅ Data structure ready for real NTU RGB+D integration")
    
    return normal_actions, anomalous_actions

if __name__ == '__main__':
    create_ntu_anomaly_split()