import streamlit as st
import google.generativeai as genai
import cv2
import numpy as np
from PIL import Image
import os

# ==============================
# 🔑 CONFIGURE GOOGLE GEMINI API
# ==============================

GOOGLE_API_KEY = "AIzaSyADneYIG2IawIwnzqMqUixqb1b5fyb5C5s"  # <-- Replace with your API key

genai.configure(api_key=GOOGLE_API_KEY)

#model = genai.GenerativeModel("gemini-1.5-flash")
model =  genai.GenerativeModel("gemini-2.0-flash")




# ==============================
# 🎨 SKIN TONE DETECTION FUNCTION
# ==============================

def detect_skin_tone(image):
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Convert to RGB again for averaging
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize for faster processing
    img_small = cv2.resize(img_rgb, (100, 100))

    avg_color = np.mean(img_small.reshape(-1, 3), axis=0)
    r, g, b = avg_color

    brightness = (r + g + b) / 3

    if brightness > 200:
        tone = "Fair"
    elif brightness > 160:
        tone = "Medium"
    elif brightness > 120:
        tone = "Olive"
    else:
        tone = "Deep"

    return tone, (int(r), int(g), int(b))


# ==============================
# 🤖 GEMINI AI RECOMMENDATION
# ==============================

#def get_fashion_recommendation(skin_tone, gender):
    prompt = f"""
    You are a professional fashion stylist.

    Provide detailed fashion recommendations for:
    Skin Tone: {skin_tone}
    Gender: {gender}

    Include:
    - Suitable dress styles (Formal, Casual, Party, Business)
    - Color palette suggestions
    - Outfit combinations
    - Accessories
    - Hairstyle suggestions
    - Why these styles suit the skin tone
    - Trend-aware suggestions

    Make it structured and well formatted.
    """

    response = model.generate_content(prompt)
    return response.text
def get_fashion_recommendation(skin_tone, gender):
    prompt = f"""
    Give concise fashion advice for:
    Skin Tone: {skin_tone}
    Gender: {gender}
    """

    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": 400,
                "temperature": 0.7
            }
        )
        return response.text

    except Exception as e:
        return f"API Error: {str(e)}"


# ==============================
# 🌟 STREAMLIT UI
# ==============================

st.set_page_config(page_title="StyleSense AI", layout="wide")

st.title("👗 StyleSense – AI Fashion Recommendation System")
st.write("Upload your photo and get AI-powered styling advice!")

# Sidebar
st.sidebar.header("User Preferences")
gender = st.sidebar.selectbox("Select Gender", ["Male", "Female", "Other"])

uploaded_file = st.file_uploader("Upload Your Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing your skin tone..."):
        skin_tone, rgb = detect_skin_tone(image)

    with col2:
        st.subheader("🎨 Skin Tone Analysis")
        st.write(f"Detected Skin Tone: **{skin_tone}**")
        st.write(f"Average RGB: {rgb}")

    if st.button("✨ Get AI Styling Recommendations"):
        with st.spinner("Generating fashion recommendations using Gemini AI..."):
            recommendation = get_fashion_recommendation(skin_tone, gender)

        st.subheader("👠 Personalized Fashion Advice")
        st.markdown(recommendation)

st.markdown("---")
st.write("Powered by Streamlit + Google Gemini AI")
