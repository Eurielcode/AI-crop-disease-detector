import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Charger le modèle entraîné
model = load_model("plant_disease_model.keras")

# Dictionnaire des classes avec solutions simples en anglais
solutions = {
    "Cassava bacterial blight": "Severity: High. Remove infected leaves. Improve field sanitation. Use resistant varieties.",
    "Cassava brown spot": "Severity: Medium. Remove affected leaves. Rotate crops. Avoid water stress.",
    "Cassava green mite": "Severity: Medium. Monitor mites. Introduce natural predators. Use acaricides if necessary.",
    "Cassava healthy": "Severity: None. Maintain good farming practices.",
    "Cassava mosaic": "Severity: High. Use disease-free cuttings. Remove infected plants. Promote resistant varieties.",
    "Tomato healthy": "Severity: None. Maintain good cultivation practices.",
    "Tomato leaf blight": "Severity: High. Remove affected leaves. Ensure proper spacing. Apply fungicides if needed.",
    "Tomato leaf curl": "Severity: High. Remove infected plants. Control whiteflies. Use resistant varieties.",
    "Tomato septoria leaf spot": "Severity: Medium. Remove affected leaves. Avoid overhead watering. Use fungicides if needed.",
    "Tomato verticulium wilt": "Severity: High. Remove infected plants. Rotate crops. Plant resistant varieties.",
    "Tomato___Bacterial_spot": "Severity: Medium. Remove infected leaves. Use copper-based sprays. Rotate crops.",
    "Tomato___Early_blight": "Severity: Medium. Remove infected leaves. Apply fungicides. Mulch to prevent soil splash.",
    "Tomato___healthy": "Severity: None. Maintain good practices.",
    "Tomato___Late_blight": "Severity: High. Remove infected leaves. Apply fungicides promptly. Avoid wet conditions.",
    "Tomato___Leaf_Mold": "Severity: Medium. Improve air circulation. Remove affected leaves. Fungicide if needed.",
    "Tomato___Septoria_leaf_spot": "Severity: Medium. Remove infected leaves. Avoid wetting foliage. Fungicide if needed.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Severity: Medium. Introduce natural predators. Spray miticides if necessary.",
    "Tomato___Target_Spot": "Severity: Medium. Remove infected leaves. Apply appropriate fungicides.",
    "Tomato___Tomato_mosaic_virus": "Severity: High. Remove infected plants. Avoid contaminated tools. Use resistant varieties.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Severity: High. Control whiteflies. Remove infected plants. Use resistant varieties."
}

# Fonction de prédiction
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    
    preds = model.predict(x)
    class_idx = np.argmax(preds, axis=1)[0]
    class_name = list(solutions.keys())[class_idx]
    
    print(f"Disease: {class_name}")
    print(solutions[class_name])

# Exemple d'utilisation
test_image = r"C:\LANCASTER UNIVERSITY\projet2\dataset\test\télécharger(1).jpg"
predict_disease(test_image)
