import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.applications import DenseNet121, ResNet50
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
from tensorflow.keras.callbacks import ReduceLROnPlateau

# Parameters
DATA_PATH = r'C:\Users\FC\Pictures\solar'  # Replace with your dataset path
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
MODELS = ["CNN", "DenseNet", "ResNet50"]
SAVE_DIR = "model_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Preprocessing: Masking function to isolate solar panels
def preprocess_image(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([30, 30, 30])
    upper_bound = np.array([200, 200, 200])
    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    result = cv2.bitwise_and(image, image, mask=mask)
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        cropped = image[y:y+h, x:x+w]
        return cv2.resize(cropped, IMG_SIZE)
    return cv2.resize(image, IMG_SIZE)

# Load images and labels
def load_images(data_path):
    images, labels = [], []
    label_map = {"clean": 0, "dusty": 1}
    for label in ["clean", "dusty"]:
        label_dir = os.path.join(data_path, label)
        day_folders = os.listdir(label_dir)
        for day_folder in day_folders:
            day_path = os.path.join(label_dir, day_folder)
            for file_name in tqdm(os.listdir(day_path), desc=f"Processing {label}/{day_folder}"):
                if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                file_path = os.path.join(day_path, file_name)
                image = cv2.imread(file_path)
                if image is None:
                    print(f"Failed to load image: {file_path}")
                    continue
                preprocessed_image = preprocess_image(image)  # Apply preprocessing
                images.append(preprocessed_image)
                labels.append(label_map[label])
    return np.array(images), np.array(labels)

# Plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Clean", "Dusty"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix: {model_name}")
    plt.savefig(os.path.join(SAVE_DIR, f"{model_name}_confusion_matrix.png"))
    plt.close()

# Plot training curves
def plot_training(history, model_name):
    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{model_name} Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.savefig(os.path.join(SAVE_DIR, f"{model_name}_training_curves.png"))
    plt.close()

# Load and preprocess data
images, labels = load_images(DATA_PATH)
images = images / 255.0  # Normalize pixel values to [0, 1]
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)
y_train = to_categorical(y_train, num_classes=2)
y_test = to_categorical(y_test, num_classes=2)

# Augment the training data
train_generator = datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

# Use MirroredStrategy for multi-GPU/CPU training
strategy = tf.distribute.MirroredStrategy()
print(f"Number of devices: {strategy.num_replicas_in_sync}")

# Function to create models
def create_model(model_name):
    if model_name == "CNN":
        model = Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(2, activation='softmax')
        ])
    elif model_name == "ResNet50":
        base_model = ResNet50(weights=None, include_top=False, input_shape=(128, 128, 3))
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(2, activation='softmax')
        ])
    elif model_name == "DenseNet":
        base_model = DenseNet121(weights=None, include_top=False, input_shape=(128, 128, 3))
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(2, activation='softmax')
        ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Train and evaluate each model
for model_name in MODELS:
    with strategy.scope():
        print(f"\nTraining {model_name}...")
        model = create_model(model_name)

        # Learning rate scheduler
        lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

        history = model.fit(train_generator, epochs=EPOCHS, validation_data=(X_test, y_test),
                            callbacks=[lr_scheduler])

        # Save the model
        model_path = os.path.join(SAVE_DIR, f"{model_name}.h5")
        model.save(model_path)
        print(f"Model saved at {model_path}")

        # Plot training curves
        plot_training(history, model_name)

        # Evaluate and plot confusion matrix
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        plot_confusion_matrix(y_true_classes, y_pred_classes, model_name)

        print(f"Classification Report for {model_name}:")
        print(classification_report(y_true_classes, y_pred_classes))