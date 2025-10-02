import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# -----------------------------
# CONFIG
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 5
class_names = ["hello", "help", "peace", "sorry", "thank_you"]
model_path = "student_model.pth"

# -----------------------------
# STUDENT MODEL SETUP
# -----------------------------
student = models.mobilenet_v3_small(pretrained=False)
student.classifier[3] = nn.Linear(1024, num_classes)
student.load_state_dict(torch.load(model_path, map_location=device))
student.to(device)
student.eval()

# -----------------------------
# TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# WEBCAM
# -----------------------------
cap = cv2.VideoCapture(0)  # 0 for default webcam
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Convert frame to PIL Image and apply transform
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img_t = transform(img).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = student(img_t)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_idx = np.argmax(probs)
        pred_label = class_names[pred_idx]

    # Display top prediction
    cv2.putText(frame, f"Prediction: {pred_label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display all probabilities
    for i, (cls, prob) in enumerate(zip(class_names, probs)):
        text = f"{cls}: {prob*100:.1f}%"
        cv2.putText(frame, text, (10, 60 + i*30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Student Model - Hand Gesture", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
