# Indian Bird Species Classification Using ResNet50 (Transfer Learning)

## Project Overview

This project uses the ResNet50 transfer learning model to classify images of 25 Indian bird species.

The trained model is integrated into a Streamlit web application that allows users to upload bird images and receive species predictions with confidence scores.

## Dataset

- Dataset: Indian Bird Species
- Total images used: 22,620
- Number of classes: 25
- Training images: 18,096
- Test images: 4,524
- Image size: 128 × 128 × 3
- Train-test split: 80% – 20%

[Dataset Source — Kaggle](https://www.kaggle.com/datasets/arjunbasandrai/25-indian-bird-species-with-226k-images)

## Model Architecture

- ResNet50 pretrained on ImageNet
- Frozen base model layers
- GlobalAveragePooling2D
- Dense layer (256 neurons, ReLU)
- Dropout (0.5)
- Dense output layer (25 classes)
- Softmax activation
- Adam optimizer
- Categorical Crossentropy loss function
- ResNet50 preprocess_input

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 83.64% |
| Precision (Macro) | 84.16% |
| Recall (Macro) | 83.59% |
| F1-score (Macro) | 83.73% |
| Correct Predictions | 3,784 |
| Incorrect Predictions | 740 |

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Pillow
- Streamlit

## Project Files

- `app.py`: Streamlit application
- `indian_bird_resnet50.keras`: Trained ResNet50 model
- `requirements.txt`: Required Python libraries
- `README.md`: Project documentation

## Installation

Install the required libraries:

`pip install -r requirements.txt`

Run the application:

`streamlit run app.py`

## Limitations

The test dataset was also used for validation during model training. Therefore, the reported test performance does not represent a fully independent evaluation.

## Conclusion

The ResNet