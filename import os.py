import os
import shutil
import random

SOURCE_DIR = r"C:\LANCASTER UNIVERSITY\projet2\dataset"
TRAIN_DIR = os.path.join(SOURCE_DIR, "train")
VAL_DIR = os.path.join(SOURCE_DIR, "val")
SPLIT_RATIO = 0.8  # 80% train, 20% val

# Créer les dossiers train et val si ils n'existent pas
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

# Lister toutes les classes (dossiers dans dataset)
classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d)) and d not in ["train", "val"]]

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(cls_path)
    random.shuffle(images)
    
    split_idx = int(len(images) * SPLIT_RATIO)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    # Créer les sous-dossiers pour chaque classe
    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
    
    # Copier les images
    for img in train_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(TRAIN_DIR, cls, img))
    for img in val_images:
        shutil.copy(os.path.join(cls_path, img), os.path.join(VAL_DIR, cls, img))

print("✅ Split train/val terminé !")
