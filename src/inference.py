import torch
import torchvision
import cv2
import time
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

# ==========================================================================================
# CONFIGURATION
# ==========================================================================================
# Mode Selection: "webcam" (live video) or "image" (single file)
INFERENCE_MODE = "webcam"
TEST_IMAGE_PATH = r"C:\Users\keles\Downloads\santiye_1.jpg"
MODEL_PATH = "hardhat_final.pth"

# Detection Settings
CONFIDENCE_THRESHOLD = 0.50  # Show objects with confidence >= 75%
WEBCAM_INPUT_WIDTH = 800     # Processing width for Webcam (Smart Resize for FPS boost)

# Colors (BGR Format) & Classes
COLOR_HARDHAT = (0, 255, 0)     # Green
COLOR_NO_HARDHAT = (0, 0, 255)  # Red
TEXT_COLOR = (255, 255, 255)    # White

CLASS_NAMES = {
    1: "Hardhat",
    2: "No-Hardhat"
}

# ==========================================================================================
# MODEL ARCHITECTURE
# ==========================================================================================
def get_model(num_classes):
    """
    Loads Faster R-CNN and adapts the head for our specific number of classes.
    """
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

# ==========================================================================================
# INFERENCE ENGINE (Drawing & Visualization)
# ==========================================================================================
def predict_and_draw(frame, model, device, threshold):
    # 1. Preprocess: Convert BGR to RGB and convert to Tensor
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_tensor = F.to_tensor(image).to(device)

    # --- Visual Settings: Dynamic Font Scaling ---
    h, w, _ = frame.shape
    # Scale font size based on image resolution (Bigger image = Bigger text)
    font_scale = min(w, h) / 1000.0
    # Adjust thickness based on scale (Minimum 1px)
    font_thickness = max(int(font_scale * 2), 1)

    # 2. Prediction: Use AMP (Automatic Mixed Precision) for speed
    with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        with torch.no_grad():
            predictions = model([image_tensor])

    # 3. Process Outputs: Move to CPU and convert to Numpy
    output = predictions[0]
    boxes = output['boxes'].cpu().float().numpy()
    scores = output['scores'].cpu().float().numpy()
    labels = output['labels'].cpu().numpy()

    # 4. Filter and Draw Loop
    for i in range(len(boxes)):
        score = scores[i]
        label_id = labels[i]
        class_name = CLASS_NAMES.get(label_id, "Unknown")

        # Skip if confidence is below threshold
        if score < threshold:
            continue

        # Skip unknown classes
        if class_name == "Unknown": continue

        # Select color based on class
        if class_name == "Hardhat":
            color = COLOR_HARDHAT
        elif class_name == "No-Hardhat":
            color = COLOR_NO_HARDHAT
        else:
            continue

        # Get coordinates and draw box
        box = boxes[i].astype(int)
        x1, y1, x2, y2 = box

        # Scale box thickness relative to image size
        box_thickness = max(int(min(w, h) / 400), 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

        # Draw Label & Score
        label_text = f"{class_name}: {score:.2f}"

        # Font Settings (Using DUPLEX for better readability)
        font = cv2.FONT_HERSHEY_DUPLEX
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)

        text_y = max(y1 - 10, text_h + 10)

        # Draw text background (Improves readability)
        cv2.rectangle(frame, (x1, text_y - text_h - 10), (x1 + text_w + 10, text_y + 10), color, -1)

        # Draw Text (Using Anti-aliasing for smooth edges)
        cv2.putText(frame, label_text, (x1 + 5, text_y),
                    font, font_scale, (255, 255, 255), font_thickness, lineType=cv2.LINE_AA)

    return frame

# ==========================================================================================
# MAIN EXECUTION
# ==========================================================================================
if __name__ == "__main__":
    print(f"Starting Inference System...")
    DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Device: {DEVICE}")

    # CUDA Optimizations
    if DEVICE.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        print("CUDA: AMP and Benchmark enabled.")

    # Load Model
    try:
        model = get_model(num_classes=3)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(DEVICE)
        model.eval()  # Set model to evaluation mode
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

    # --- WEBCAM MODE ---
    if INFERENCE_MODE == "webcam":
        print("Webcam Active. Press 'Q' to exit.")
        cap = cv2.VideoCapture(0)
        # Try to set camera to HD resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        prev_time = time.time()
        fps = 0  # Smoothed FPS

        try:
            while True:
                ret, frame = cap.read()
                if not ret: break

                # Smart Resize: Downscale input for faster processing
                h, w = frame.shape[:2]
                new_w = WEBCAM_INPUT_WIDTH
                new_h = int(new_w / (w / h))
                resized_frame = cv2.resize(frame, (new_w, new_h))

                # Run Prediction
                processed_frame = predict_and_draw(resized_frame, model, DEVICE, CONFIDENCE_THRESHOLD)

                # FPS Calculation (Smoothed)
                curr_time = time.time()
                delta = curr_time - prev_time
                prev_time = curr_time
                if delta > 0:
                    curr_fps = 1 / delta
                    fps = 0.9 * fps + 0.1 * curr_fps  # Smooth filter

                # Display FPS
                cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                cv2.imshow('Hardhat Detection (AMP Enabled)', processed_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    # --- IMAGE MODE (Single Shot) ---
    elif INFERENCE_MODE == "image":
        print(f"Processing Image: {TEST_IMAGE_PATH}")
        frame = cv2.imread(TEST_IMAGE_PATH)
        if frame is None:
            print("❌ Error: Could not load image.")
            exit()

        # Run Prediction (On full resolution image)
        processed_frame = predict_and_draw(frame, model, DEVICE, CONFIDENCE_THRESHOLD)

        # Save Result
        cv2.imwrite("result_amp.jpg", processed_frame)
        print("✅ Saved to result_amp.jpg")

        # --- RESIZABLE WINDOW SETUP ---
        window_name = 'Resizable Result'

        # 1. Create window and set flag to NORMAL (Allows resizing)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        # 2. Set initial window size to reasonable HD resolution
        cv2.resizeWindow(window_name, 1280, 720)

        # 3. Show Image
        cv2.imshow(window_name, processed_frame)

        cv2.waitKey(0)
        cv2.destroyAllWindows()