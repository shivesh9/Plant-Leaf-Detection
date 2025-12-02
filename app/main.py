import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page Config (Must be first)
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

import base64

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_png_as_page_bg(png_file):
    bin_str = get_base64_of_bin_file(png_file)
    page_bg_img = '''
    <style>
    .stApp {
        background-image: url("data:image/png;base64,%s");
        background-size: 100%% 100%%;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    .main {
        background-color: rgba(255, 255, 255, 0.2); /* Semi-transparent white overlay */
        padding: 20px;
        border-radius: 10px;
        color: #31333F;
    }
    .stButton>button {
        width: 100%%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border: none;
        padding: 10px;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    h1 {
        color: #1B5E20; /* Darker green for better contrast */
        text-align: center;
        font-family: 'Helvetica', sans-serif;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
    }
    .prediction-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    </style>
    ''' % bin_str
    st.markdown(page_bg_img, unsafe_allow_html=True)

# Set Background
try:
    set_png_as_page_bg('d:/CODING/Pdisease/component/bg-image.jpeg')
except Exception as e:
    st.warning(f"Could not load background image: {e}")

# Load Model
MODEL_PATH = 'd:/CODING/Pdisease/models/plant_disease_model.h5'
CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight', 
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot', 
    'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot', 
    'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus', 
    'Tomato_healthy'
]

# Helper classes for loading (keeping them to be safe)
class FixedInputLayer(tf.keras.layers.InputLayer):
    def __init__(self, batch_shape=None, **kwargs):
        if batch_shape is not None:
            kwargs['batch_input_shape'] = batch_shape
        super(FixedInputLayer, self).__init__(**kwargs)

class DTypePolicy(tf.keras.mixed_precision.Policy):
    def __init__(self, name, **kwargs):
        super(DTypePolicy, self).__init__(name, **kwargs)
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)
    
    def get_config(self):
        return {'name': self.name}

@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model(MODEL_PATH, compile=False)
    except:
        return tf.keras.models.load_model(MODEL_PATH, custom_objects={'InputLayer': FixedInputLayer, 'DTypePolicy': DTypePolicy}, compile=False)

model = load_model()

def predict(image):
    image = image.resize((256, 256))
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = tf.expand_dims(img_array, 0)
    
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    
    return predicted_class, confidence

# Sidebar
with st.sidebar:
    st.title("🌿 PlantDoctor")
    st.markdown("---")
    st.subheader("About")
    st.write("This AI-powered app detects plant diseases from leaf images using a MobileNetV2 Deep Learning model.")
    st.markdown("---")
    st.subheader("Instructions")
    st.write("1. Upload a clear image of a plant leaf.")
    st.write("2. Click 'Predict'.")
    st.write("3. View the diagnosis and confidence score.")
    st.markdown("---")
    st.write("Made with ❤️ by Shivesh")

# Main Content
st.title("Plant Disease Prediction")
st.markdown("<h3 style='text-align: center; color: white;'>Upload an image of a plant leaf to detect disease.</h3>", unsafe_allow_html=True)
st.write("")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1], gap="medium")
    
    with col1:
        st.image(image, caption='Uploaded Image', use_column_width=True)
    
    with col2:
        st.write("") # Spacer
        st.write("")
        if st.button('🔍 Predict Disease'):
            with st.spinner('Analyzing...'):
                predicted_class, confidence = predict(image)
                
                # Determine status
                if "healthy" in predicted_class.lower():
                    status_icon = "🌿"
                    status_color = "green"
                else:
                    status_icon = "⚠️"
                    status_color = "#d32f2f"
                
                # Display Result Card
                st.markdown(f"""
                <div class="prediction-card">
                    <h2 style="color: {status_color}; margin-bottom: 10px;">{status_icon} {predicted_class.replace('_', ' ')}</h2>
                    <p style="font-size: 20px; color: #333;">Confidence: <strong>{confidence}%</strong></p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("")
                st.progress(int(confidence))
                
                if confidence < 70:
                    st.warning("⚠️ Low confidence. Please ensure the image is clear and contains a plant leaf.")
