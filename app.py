import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# =============================
# Classes (DEFINED FIRST)
# =============================
class_names = [
    "Cassava bacterial blight",
    "Cassava brown spot",
    "Cassava green mite",
    "Cassava healthy",
    "Cassava mosaic",
    "Tomato healthy",
    "Tomato leaf blight",
    "Tomato leaf curl",
    "Tomato septoria leaf spot",
    "Tomato verticillium wilt",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]

# =============================
# Load model
# =============================
MODEL_PATH = "plant_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Debug info (SAFE NOW)
st.write("Model output shape:", model.output_shape)
st.write("Number of class_names:", len(class_names))

# =============================
# Knowledge base
# =============================
disease_data = {
    name: {
        "severity": "Medium",
        "causes": ["Environmental stress", "Pathogen exposure"],
        "short_term": ["Leaf damage", "Reduced photosynthesis"],
        "long_term": ["Yield reduction"],
        "solutions": [
            "Remove affected leaves",
            "Apply appropriate treatment",
            "Improve field hygiene"
        ],
        "recovery": "2–3 weeks",
        "follow_up": "Upload a new photo after 14 days"
    } for name in class_names
}

# --- Overrides ---
disease_data["Cassava bacterial blight"].update({
    "severity": "High",
    "causes": [
        "Bacterial infection (Xanthomonas)",
        "High humidity",
        "Infected cuttings"
    ],
    "short_term": ["Wilting leaves", "Water-soaked lesions"],
    "long_term": ["Severe yield loss", "Field contamination"],
    "solutions": [
        "Use certified disease-free cuttings",
        "Remove and burn infected plants",
        "Apply copper-based bactericides (Copper Oxychloride)",
        "Disinfect tools"
    ],
    "recovery": "2–4 weeks if treated early",
    "follow_up": "Take a new photo after 14 days"
})

disease_data["Cassava mosaic"].update({
    "severity": "High",
    "causes": ["Viral infection", "Whitefly transmission"],
    "short_term": ["Mosaic leaf patterns", "Leaf distortion"],
    "long_term": ["Very low yield", "No recovery possible"],
    "solutions": [
        "Remove infected plants immediately",
        "Plant resistant varieties",
        "Control whiteflies (Neem-based insecticide)"
    ],
    "recovery": "No cure (prevention only)",
    "follow_up": "Weekly monitoring required"
})

disease_data["Tomato___Late_blight"].update({
    "severity": "High",
    "causes": ["Fungal infection (Phytophthora)", "Wet and cold conditions"],
    "short_term": ["Rapid leaf decay", "Dark lesions"],
    "long_term": ["Complete crop loss"],
    "solutions": [
        "Apply fungicide immediately (Mancozeb / Ridomil)",
        "Destroy infected plants",
        "Avoid leaf wetness"
    ],
    "recovery": "Critical – act immediately",
    "follow_up": "Recheck after 5–7 days"
})

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="🌱 AI Crop Disease Detection", page_icon="🌱")

st.title("🌱 AI Crop Disease Detection System")
st.markdown(
    "Upload a **leaf image** to identify the disease and receive "
    "**clear, structured and actionable guidance**."
)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

CONFIDENCE_THRESHOLD = 0.6

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    # 🔐 SAFETY CHECK (VERY IMPORTANT)
    if class_index >= len(class_names):
        st.error("⚠️ Model output does not match class list.")
        st.stop()

    disease = class_names[class_index]
    info = disease_data[disease]

    st.image(img, caption="Uploaded leaf image", width=400)

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"⚠️ Low confidence ({confidence*100:.2f}%). "
            "Please upload a clearer image."
        )
    else:
        st.success(f"🦠 Disease Detected: **{disease}**")
        st.markdown(f"📊 **Confidence:** {confidence*100:.2f}%")
        st.markdown(f"⚠️ **Severity:** {info['severity']}")

        st.markdown("### 🔍 Causes")
        for c in info["causes"]:
            st.markdown(f"- {c}")

        st.markdown("### ⚡ Short-term consequences")
        for c in info["short_term"]:
            st.markdown(f"- {c}")

        st.markdown("### ⏳ Medium / long-term consequences")
        for c in info["long_term"]:
            st.markdown(f"- {c}")

        st.markdown("### 💡 Recommended solutions")
        for s in info["solutions"]:
            st.markdown(f"- {s}")

        st.markdown(f"🕒 **Expected recovery:** {info['recovery']}")
        st.markdown(f"📸 **Follow-up:** {info['follow_up']}")
