import streamlit as st
from tensorflow.keras.models import load_model
from keras.applications.resnet50 import preprocess_input
from PIL import Image
import numpy as np
import cv2

model = load_model('indian_bird_resnet50.keras')  # Eğitilmiş modeli yükler

def process_image(img):
    img = np.array(img.convert("RGB"))  # RGB ve NumPy dönüşümü
    img = cv2.resize(img, (128,128))  # Görüntüyü boyutlandırır
    img = preprocess_input(img.astype('float32'))  # ResNet50 ön işleme
    img = np.expand_dims(img, axis=0)  # Batch boyutu ekler
    return img

st.title("Indian Bird Species Classification - ResNet50")
st.write("Upload a bird image to classify its species.")

file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if file is None:  # Görüntü yüklenmediyse
    st.stop()

img = Image.open(file)  # Görüntüyü açar
st.image(img, caption='Uploaded Image', use_container_width=True)

image = process_image(img)  # Görüntüyü modele hazırlar
prediction = model.predict(image)  # Tahmin yapar
predicted_class = np.argmax(prediction)  # En yüksek olasılıklı sınıf

class_names = [
    'Asian Green Bee-Eater',
    'Brown-Headed Barbet',
    'Cattle Egret',
    'Common Kingfisher',
    'Common Myna',
    'Common Rosefinch',
    'Common Tailorbird',
    'Coppersmith Barbet',
    'Forest Wagtail',
    'Gray Wagtail',
    'Hoopoe',
    'House Crow',
    'Indian Grey Hornbill',
    'Indian Peacock',
    'Indian Pitta',
    'Indian Roller',
    'Jungle Babbler',
    'Northern Lapwing',
    'Red-Wattled Lapwing',
    'Ruddy Shelduck',
    'Rufous Treepie',
    'Sarus Crane',
    'White Wagtail',
    'White-Breasted Kingfisher',
    'White-Breasted Waterhen'
]

st.write(f"Prediction: {class_names[predicted_class]}")  # Tahmin edilen tür
st.write(f"Confidence: {np.max(prediction)*100:.2f}%")  # Tahmin güven oranı