import os
import shutil
import random

# Paths
source_dir = "../dataset"
train_dir = "dataset/train"
val_dir = "dataset/val"

# Split ratio
split_ratio = 0.7

# Create train/val folders
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

for cls in classes:
    src_path = os.path.join(source_dir, cls)
    
    # Create class folders in train and val
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    
    images = os.listdir(src_path)
    random.shuffle(images)
    
    split_index = int(len(images) * split_ratio)
    
    train_images = images[:split_index]
    val_images = images[split_index:]
    
    # Move files
    for img in train_images:
        shutil.copy(os.path.join(src_path, img),
                    os.path.join(train_dir, cls, img))
    
    for img in val_images:
        shutil.copy(os.path.join(src_path, img),
                    os.path.join(val_dir, cls, img))

print("Dataset split completed!")