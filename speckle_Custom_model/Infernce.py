from ultralytics import YOLO
import cv2
import os

# ============================
# CONFIG
# ============================
MODEL_PATH = r"D:/Oral_Cancer_detection/Custom_AI_Model/Detection/train9/weights/best.pt"
IMAGE_DIR  = r"C:/Users/Nikhil.H/Desktop/test images1/test_data"   # Folder with all test images
OUTPUT_DIR = r"D:/Oral_Cancer_detection/Custom_AI_Model/Detection/train9/inference_results"

CONF_THRES = 0.25

# Your class names (same order as training)
CLASS_NAMES = {
    0: "benign",
    1: "malignant"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================
# LOAD MODEL
# ============================
model = YOLO(MODEL_PATH)

# ============================
# RUN INFERENCE ON FULL FOLDER
# ============================
for file in os.listdir(IMAGE_DIR):

    if not file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        continue

    img_path = os.path.join(IMAGE_DIR, file)
    img = cv2.imread(img_path)

    results = model(img, conf=CONF_THRES)[0]

    # ============================
    # DRAW PREDICTIONS
    # ============================
    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"

            # Bounding Box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label Background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 5, y1), (0, 255, 0), -1)

            # Label Text
            cv2.putText(
                img, label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 2
            )

    # ============================
    # SAVE OUTPUT
    # ============================
    save_path = os.path.join(OUTPUT_DIR, file)
    cv2.imwrite(save_path, img)

    print(f"✅ Processed: {file}")

print("\n✅✅ FULL DIRECTORY INFERENCE COMPLETED ✅✅")
