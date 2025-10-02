import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import transforms
from collections import deque

# -------------------------
# Squeeze-and-Excitation Block
# -------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

# -------------------------
# TinyCNN v4 (~700KB)
# -------------------------
class TinyCNNv4(nn.Module):
    def __init__(self, num_classes=5):
        super(TinyCNNv4, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.dw4 = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw4 = nn.Conv2d(128, 128, 1)
        self.bn4 = nn.BatchNorm2d(128)
        self.se = SEBlock(128)
        self.dw_extra = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw_extra = nn.Conv2d(128, 128, 1)
        self.bn_extra = nn.BatchNorm2d(128)
        self.dw = nn.Conv2d(128, 128, 3, stride=1, padding=1, groups=128)
        self.pw = nn.Conv2d(128, 192, 1)
        self.bn5 = nn.BatchNorm2d(192)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.6)  # Increased from 0.5
        self.fc = nn.Linear(192, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.pw4(self.dw4(x))))
        x = self.se(x)
        x = F.relu(self.bn_extra(self.pw_extra(self.dw_extra(x))))
        x = F.relu(self.bn5(self.pw(self.dw(x))))
        x = self.gap(x).view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

# -------------------------
# Preprocessing
# -------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# -------------------------
# Load Model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TinyCNNv4(num_classes=5).to(device)
try:
    model.load_state_dict(torch.load("tinycnn_v4_finetuned.pth", map_location=device))
except RuntimeError as e:
    print(f"Error loading model: {e}. Please retrain with TinyCNNv4 architecture.")
    exit()
model.eval()

# Class labels
classes = ['hello', 'help', 'peace', 'sorry', 'thank_you']

# -------------------------
# Hand Region Cropping
# -------------------------
def crop_hand_region(frame, margin=20):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        x1, y1 = max(x - margin, 0), max(y - margin, 0)
        x2, y2 = min(x + w + margin, frame.shape[1]), min(y + h + margin, frame.shape[0])
        return frame[y1:y2, x1:x2]
    return frame

# -------------------------
# Live Inference with Smoothing
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Temporal smoothing
prob_buffer = deque(maxlen=7)  # Increased from 5
conf_threshold = 0.4  # Lowered from 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Crop hand region
    cropped_frame = crop_hand_region(frame)
    if cropped_frame.size == 0:
        cropped_frame = frame  # Fallback to full frame if cropping fails

    # Preprocess with histogram equalization
    frame_yuv = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2YUV)
    frame_yuv[:,:,0] = cv2.equalizeHist(frame_yuv[:,:,0])
    frame_rgb = cv2.cvtColor(frame_yuv, cv2.COLOR_YUV2RGB)
    input_tensor = transform(frame_rgb).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        prob_buffer.append(probabilities.cpu().numpy())

    # Average probabilities
    avg_probs = np.mean(prob_buffer, axis=0)
    pred_idx = np.argmax(avg_probs)
    pred_conf = avg_probs[pred_idx]
    pred_label = classes[pred_idx] if pred_conf >= conf_threshold else "Uncertain"

    # Display prediction and probabilities
    text = f"{pred_label}: {pred_conf:.2f}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    for i, cls in enumerate(classes):
        prob_text = f"{cls}: {avg_probs[i]:.2f}"
        cv2.putText(frame, prob_text, (10, 60 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Live Gesture Recognition", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("✅ Live inference stopped.")