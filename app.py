import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# -----------------------
# Load model and labels
# -----------------------
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("multi_food_model.keras")
    with open("multi_class_names.json", "r") as f:
        labels = json.load(f)
    return model, labels

model, class_names = load_model_and_labels()

try:
    H, W = model.input_shape[1], model.input_shape[2]
    if H is None or W is None:
        H, W = 224, 224
except Exception:
    H, W = 224, 224

# -----------------------
# Calorie reference info
# -----------------------
calories_info = {
    "aloo_paratha": 320,
    "dhokla": 150,
    "dosa": 168,
    "idli": 58,
    "malai_kofta": 360,
    "pizza": 266,
    "puran_poli": 290,
    "samosa": 262,
    "streak": 271,
    "sambar": 120,
    "chutney_red": 100,
    "chutney_white": 90,
    "coconut_chutney": 90,
    "rice": 130,
    "poha": 180,
    "upma": 190,
}

portion_factors = {"¼x": 0.25, "½x": 0.5, "1x": 1.0, "2x": 2.0}

# -----------------------
# Prediction Helper
# -----------------------
def preprocess_pil(img: Image.Image, scale_mode: str):
    img = img.resize((W, H))
    arr = tf.keras.utils.img_to_array(img)
    if scale_mode == "Normalize (/255)":
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image(image, threshold=0.3, scale_mode="Normalize (/255)"):
    x = preprocess_pil(image, scale_mode)
    preds = model.predict(x, verbose=0)[0]
    detected = [(class_names[i], float(preds[i])) for i in range(len(class_names)) if preds[i] >= threshold]
    return detected, preds

# -----------------------
# BMI & Advice
# -----------------------
def calculate_bmi(weight, height_cm):
    height_m = height_cm / 100
    return weight / (height_m ** 2)

def get_bmi_advice(bmi):
    if bmi < 18.5:
        return f"⚠️ Your BMI is {bmi:.1f} (Underweight). Increase calorie intake slightly."
    elif 18.5 <= bmi < 24.9:
        return f"✅ Your BMI is {bmi:.1f} (Normal). Maintain a balanced diet."
    elif 25 <= bmi < 29.9:
        return f"⚠️ Your BMI is {bmi:.1f} (Overweight). Reduce portion size moderately."
    else:
        return f"🚨 Your BMI is {bmi:.1f} (Obese). Reduce calorie intake significantly."

# -----------------------
# Streamlit UI
# -----------------------
st.title("🍽️ AI Food Recognition, Calorie & Diet Guidance System")

# Sidebar for personal data
st.sidebar.header("👤 Your Info")
weight = st.sidebar.number_input("Weight (kg):", min_value=30.0, max_value=200.0, value=60.0)
height = st.sidebar.number_input("Height (cm):", min_value=100.0, max_value=220.0, value=165.0)
bmi = calculate_bmi(weight, height)
st.sidebar.markdown(get_bmi_advice(bmi))
st.sidebar.markdown("---")

uploaded_file = st.file_uploader("📸 Upload your food image...", type=["jpg", "jpeg", "png", "webp"])
threshold = st.slider("Detection Threshold", 0.1, 1.0, 0.3, 0.05)
scale_mode = st.selectbox("Input scaling", ["Normalize (/255)", "Raw (0–255)"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    st.write("🔍 Analyzing image...")

    detected_items, _ = predict_image(image, threshold, scale_mode)
    detected_foods = [food for food, _ in detected_items]

    if not detected_items:
        st.warning("❌ No food detected. You can add items manually below.")
    else:
        st.subheader("✅ Detected Food Items (Adjust Portion Size)")

    total_calories = 0.0

    # Loop detected foods
    for food, confidence in detected_items:
        base = calories_info.get(food.lower())
        st.markdown(f"### 🍛 {food.capitalize()} — Confidence: {confidence:.1%}")

        if base is not None:
            portion = st.selectbox(f"Portion for {food.capitalize()}",
                                   list(portion_factors.keys()), key=f"portion_{food}")
            adjusted = base * portion_factors[portion]
            total_calories += adjusted
            st.write(f"🔥 Estimated Calories: **{adjusted:.0f} kcal** ({portion})")
        else:
            st.info("Calorie info not available for this item.")

        st.markdown("---")

    # -----------------------
    # Manual Add Section
    # -----------------------
    st.subheader("➕ Add Missed Food Items Manually")
    manual_food = st.text_input("Enter food name (e.g. 'idli', 'sambar', 'rice'):")
    manual_portion = st.selectbox("Portion size", list(portion_factors.keys()), key="manual_portion")

    if st.button("Add Food"):
        if manual_food.lower() in calories_info:
            base = calories_info[manual_food.lower()]
            added_calories = base * portion_factors[manual_portion]
            total_calories += added_calories
            st.success(f"✅ Added {manual_food.capitalize()} ({manual_portion}) — {added_calories:.0f} kcal")
        else:
            st.error("❌ Food not recognized in calorie database. Please try another name.")

    # -----------------------
    # Final Calorie Summary & Advice
    # -----------------------
    st.markdown("---")
    st.subheader("🥗 Total Estimated Calories:")
    st.success(f"**{total_calories:.0f} kcal** (including manual additions)")

    st.subheader("💡 Personalized Recommendation:")
    if bmi < 18.5:
        st.info("You’re underweight — consider slightly increasing your meal portions (1.5x–2x).")
    elif 18.5 <= bmi < 24.9:
        st.success("You’re healthy! Keep your portion sizes consistent.")
    elif 25 <= bmi < 29.9:
        st.warning("You’re overweight — reduce portions to ½x and avoid fried foods.")
    else:
        st.error("You’re obese — reduce high-calorie foods and focus on lighter meals.")

else:
    st.info("Please upload a food image to start analysis.")
