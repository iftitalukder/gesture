import cv2
import os
import time

# Output directory (manually change this)
OUTPUT_DIR = 'test_dataset//'  # Change 'unknown' to 'hello', 'help', etc.

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Press 's' to capture a photo, 'q' to quit.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Display frame
    cv2.imshow("Webcam - Press 's' to capture, 'q' to quit", frame)

    # Capture on 's' key
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(OUTPUT_DIR, f"image_{count}_{timestamp}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        count += 1
    elif key == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print(f"Captured {count} images in {OUTPUT_DIR}")