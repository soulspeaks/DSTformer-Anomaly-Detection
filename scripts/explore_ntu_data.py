import os
import numpy as np

def explore_ntu_data():
    """Explore the structure of your NTU RGB+D dataset"""
    data_path = "./data/raw/NTU_RGBD"
    
    if not os.path.exists(data_path):
        print(f"❌ Data path not found: {data_path}")
        print("Please make sure your NTU RGB+D data is in the correct folder.")
        return
    
    print(f"📁 Exploring NTU RGB+D data in: {data_path}")
    
    # List all files and folders
    items = os.listdir(data_path)
    print(f"📊 Found {len(items)} items in data directory")
    
    # Show first few items
    for item in items[:10]:
        item_path = os.path.join(data_path, item)
        if os.path.isdir(item_path):
            print(f"📂 Folder: {item}")
            subitems = os.listdir(item_path)[:3]  # Show first 3 files
            for subitem in subitems:
                print(f"   📄 {subitem}")
        else:
            print(f"📄 File: {item}")
    
    # Check for common NTU file formats
    npy_files = [f for f in items if f.endswith('.npy')]
    skeleton_files = [f for f in items if 'skeleton' in f.lower() or 'pose' in f.lower()]
    txt_files = [f for f in items if f.endswith('.txt')]
    
    print(f"\n🔍 File type summary:")
    print(f"   .npy files: {len(npy_files)}")
    print(f"   skeleton/pose files: {len(skeleton_files)}")
    print(f"   .txt files: {len(txt_files)}")
    
    # If we find .npy files, examine one to understand the structure
    if npy_files:
        sample_file = os.path.join(data_path, npy_files[0])
        print(f"\n🔬 Examining sample file: {npy_files[0]}")
        try:
            data = np.load(sample_file)
            print(f"   Shape: {data.shape}")
            print(f"   Data type: {data.dtype}")
            print(f"   Sample data:\n{data[0] if len(data.shape) > 1 else data}")
        except Exception as e:
            print(f"   Error loading file: {e}")

if __name__ == '__main__':
    explore_ntu_data()