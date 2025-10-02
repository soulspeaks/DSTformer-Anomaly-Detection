import os
import shutil

def organize_ntu_data():
    """Help organize NTU RGB+D data structure"""
    raw_path = "./data/raw/NTU_RGBD"
    
    if not os.path.exists(raw_path):
        print(f"❌ NTU data folder not found: {raw_path}")
        print("Please extract your NTU RGB+D dataset to this folder.")
        return
    
    print(f"📁 NTU data found at: {raw_path}")
    
    # List contents
    items = os.listdir(raw_path)
    print(f"📊 Found {len(items)} items:")
    
    for item in items:
        item_path = os.path.join(raw_path, item)
        if os.path.isdir(item_path):
            print(f"📂 Folder: {item}")
            # Count .skeleton files
            skeleton_files = [f for f in os.listdir(item_path) if f.endswith('.skeleton')]
            if skeleton_files:
                print(f"   📄 {len(skeleton_files)} .skeleton files")
        else:
            if item.endswith('.skeleton'):
                print(f"📄 Skeleton file: {item}")
            else:
                print(f"📄 File: {item}")
    
    print("\n🎯 Your NTU RGB+D data is ready!")
    print("💡 The data loader will automatically detect .skeleton files")

if __name__ == '__main__':
    organize_ntu_data()