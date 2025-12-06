from ultralytics import YOLO
import albumentations as A
import torch
import cv2

# Check if GPU is available; otherwise, use CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Define the preprocessing transformations using albumentations
transform = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),  # Random Contrast and Brightness
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),  # Random Hue/Saturation/Value
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0),  # Normalize for pretrained models
])

# Custom function to apply albumentations preprocessing to an image
def apply_transform(image):
    return transform(image=image)["image"]

# Path to your dataset and config file
data_path = "config.yaml"  # Dataset configuration file

if _name_ == "_main_":  # Ensure safe multiprocessing
    # Load the YOLOv8 model (YOLO11n model in your case)
    model = YOLO("yolo11n.pt").to(device)  # Load model and move to available device

    # Train the model with your custom preprocessing and internal YOLOv8 augmentation
    train_results = model.train(
        data=data_path,  # Path to your dataset config file
        epochs=10,  # Number of epochs
        imgsz=640,  # Image size
        batch=16,  # Batch size
        device=device,  # Use GPU if available, else fallback to CPU
        augment=True,  # Enable YOLO internal augmentation
    )

    # Evaluate model performance on the validation set
    metrics = model.val(device=device)  # Ensure evaluation also runs on the selected device