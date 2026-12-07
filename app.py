
import streamlit as st
import cv2
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Page configuration
st.set_page_config(
    page_title="Fruit Image Classification",
    page_icon="🍎",
    layout="centered"
)

st.title("🍎 Fruit Image Classification Using OpenCV")
st.write("Upload a fruit image to identify its category using KNN.")

# Paths
DATASET_PATH = "dataset/Training"
MODEL_PATH = "models/fruit_model.pkl"

IMAGE_SIZE = (64, 64)

# HOG feature extractor
hog = cv2.HOGDescriptor(
    (64, 64),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

# Image preprocessing and feature extraction
def extract_features(image):

    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = hog.compute(gray)

    return features.flatten()


# Load dataset and train model
@st.cache_resource
def train_model():

    features = []
    labels = []

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "Training folder not found. "
            "Place your fruit dataset inside dataset/Training."
        )

    categories = sorted(os.listdir(DATASET_PATH))

    for category in categories:

        category_path = os.path.join(
            DATASET_PATH,
            category
        )

        if not os.path.isdir(category_path):
            continue

        for image_name in os.listdir(category_path):

            image_path = os.path.join(
                category_path,
                image_name
            )

            image = cv2.imread(image_path)

            if image is None:
                continue

            feature = extract_features(image)

            features.append(feature)
            labels.append(category)

    if len(features) == 0:
        raise ValueError("No valid images found in the dataset.")

    X = np.array(features)
    y = np.array(labels)

    unique_labels, counts = np.unique(
        y,
        return_counts=True
    )

    if len(unique_labels) < 2 or min(counts) < 2:
        raise ValueError(
            "At least two fruit categories are required, "
            "with at least two images in each category."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = KNeighborsClassifier(
        n_neighbors=min(5, len(X_train)),
        metric="euclidean"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    return model, accuracy, report, cm


# Load or train model
if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

    st.success("Trained model loaded successfully!")

else:

    try:

        with st.spinner("Training Fruit Classification Model..."):

            model, accuracy, report, cm = train_model()

        st.success("Model trained successfully!")

        st.subheader("Model Performance")

        st.metric(
            "Accuracy",
            f"{accuracy:.2%}"
        )

        with st.expander("Classification Report"):
            st.text(report)

        with st.expander("Confusion Matrix"):
            st.write(cm)

    except Exception as e:

        st.error(str(e))
        st.stop()


# Image upload
st.subheader("Upload Fruit Image")

uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Unable to read the uploaded image.")

    else:

        # Display uploaded image
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            rgb_image,
            caption="Uploaded Fruit Image",
            width=300
        )

        # Extract features
        feature = extract_features(image)

        feature = feature.reshape(1, -1)

        # Prediction
        if st.button("Predict Fruit"):

            prediction = model.predict(feature)[0]

            probabilities = model.predict_proba(feature)[0]

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Fruit: {prediction}"
            )

            st.subheader("Prediction Probabilities")

            probability_data = {
                "Fruit": model.classes_,
                "Probability": probabilities
            }

            import pandas as pd

            probability_df = pd.DataFrame(
                probability_data
            ).sort_values(
                by="Probability",
                ascending=False
            )

            st.bar_chart(
                probability_df.set_index("Fruit")
            )

st.divider()

st.caption(
    "Developed using OpenCV, HOG Feature Extraction "
    "and K-Nearest Neighbors."
)
