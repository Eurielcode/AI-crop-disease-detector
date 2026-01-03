from PIL import Image, ImageFile
import os

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_DIR = r"C:\LANCASTER UNIVERSITY\projet2\dataset"

def clean_dataset(path):
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                file_path = os.path.join(root, file)
                try:
                    with Image.open(file_path) as img:
                        img.load()
                except Exception:
                    print("DELETED:", file_path)
                    os.remove(file_path)

clean_dataset(DATASET_DIR)
