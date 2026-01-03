

import os
import cv2

DATASET_DIR = r"C:\LANCASTER UNIVERSITY\projet2\dataset"

for root, dirs, files in os.walk(DATASET_DIR):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)
            if img is None:
                print("Supprimé:", img_path)
                os.remove(img_path)
