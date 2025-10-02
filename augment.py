import os
from torchvision import transforms
from PIL import Image
import random

# --- CONFIG ---
source_dir = "dataset"          # Original images
processed_dir = "processed"     # Augmented images
num_augmented = 5               # Number of augmented copies per original image

# Create processed folder structure
if not os.path.exists(processed_dir):
    os.makedirs(processed_dir)
for class_name in os.listdir(source_dir):
    os.makedirs(os.path.join(processed_dir, class_name), exist_ok=True)

# --- AUGMENTATIONS ---
augmentations = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.2)),  # keep image size fixed
])

# --- PROCESS DATA ---
for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)
        image = Image.open(img_path).convert("RGB")

        # Save original image
        image.save(os.path.join(processed_dir, class_name, img_name))

        # Generate augmented copies
        for i in range(num_augmented):
            aug_img = augmentations(image)
            base, ext = os.path.splitext(img_name)
            aug_img_name = f"{base}_aug{i}{ext}"
            aug_img.save(os.path.join(processed_dir, class_name, aug_img_name))

print("Augmentation complete! Check folder:", processed_dir)
