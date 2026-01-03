import os
import cv2
import numpy as np

DATASET_DIR = r"C:\LANCASTER UNIVERSITY\projet2\dataset"
IMG_SIZE = 128   # réduit pour économiser la mémoire

def load_data(split):
    X, y = [], []
    split_path = os.path.join(DATASET_DIR, split)

    classes = sorted(os.listdir(split_path))
    class_to_label = {cls: i for i, cls in enumerate(classes)}

    for cls in classes:
        cls_path = os.path.join(split_path, cls)

        if not os.path.isdir(cls_path):
            continue

        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)

            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype(np.float32) / 255.0  # normalisation directe

                X.append(img)
                y.append(class_to_label[cls])

            except Exception as e:
                # ignore silencieusement les fichiers problématiques
                continue

    return np.array(X, dtype=np.float32), np.array(y), class_to_label


# ===== Chargement =====
X_train, y_train, class_map = load_data("train")
X_val, y_val, _ = load_data("val")

print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
print("Classes:", class_map)
