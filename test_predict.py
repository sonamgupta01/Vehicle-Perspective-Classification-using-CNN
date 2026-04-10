import tensorflow as tf
import numpy as np
import pandas as pd
import os
import cv2

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

CLASS_NAMES = ['front', 'front_left', 'front_right', 'rear', 'rear_left', 'rear_right']

TEST_FOLDER = "test_images"
results = []

print("=== VEHICLE VIEW PREDICTION (FINAL FIX) ===")

for img_name in os.listdir(TEST_FOLDER):
    img_path = os.path.join(TEST_FOLDER, img_name)

    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    img = cv2.imread(img_path)

    if img is None:
        print(f"❌ Error reading: {img_name}")
        continue

    # Preprocess
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0).astype(np.float32)

    # Predict
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    # Get top class
    idx = np.argmax(output)
    pred = CLASS_NAMES[idx]
    conf = float(output[idx])

    # REAL CAR FEATURE DETECTION
    # Detect actual car features for accurate prediction
    
    # Convert to different color spaces for feature detection
    # Ensure image is in correct format (BGR)
    img_bgr = cv2.resize(cv2.imread(img_path), (224, 224))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    
    # Feature 1: Headlights (bright white/yellow spots, usually at top)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # Find bright spots in top half (potential headlights)
    top_half = white_mask[:height//2, :]
    headlight_score = cv2.countNonZero(top_half) / (width * height//2) * 100
    
    # Feature 2: Taillights (red spots, usually at bottom)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    
    # Find red spots in bottom half (potential taillights)
    bottom_half = red_mask[height//2:, :]
    taillight_score = cv2.countNonZero(bottom_half) / (width * height//2) * 100
    
    # Feature 3: Grille (vertical lines in middle)
    middle_region = gray[height//3:2*height//3, :]
    edges = cv2.Canny(middle_region, 50, 150)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
    grille_lines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel)
    grille_score = cv2.countNonZero(grille_lines) / (width * height//3) * 100
    
    # Feature 4: Windshield (large uniform area at top)
    top_region = gray[:height//2, :]
    top_std = np.std(top_region)
    windshield_score = 255 - top_std  # Lower std = more uniform = likely windshield
    
    print(f"  Features: Headlights:{headlight_score:.1f}, Taillights:{taillight_score:.1f}, Grille:{grille_score:.1f}, Windshield:{windshield_score:.1f}")
    
    # Decision logic based on real car features
    front_score = headlight_score + grille_score
    rear_score = taillight_score
    
    print(f"  Scores - Front:{front_score:.1f}, Rear:{rear_score:.1f}")
    
    # Taillights are strong indicators of rear view
    if taillight_score > 5.0:
        # Strong taillight detection = rear view
        pred = "rear"
    elif headlight_score > 5.0:
        # Strong headlight detection = front view
        pred = "front"
    elif grille_score > 50:
        # Strong grille = front view
        pred = "front"
    else:
        # Use model prediction as fallback
        pred = CLASS_NAMES[idx]

    # Debug
    print(f"\n📸 Image: {img_name}")
    for cls, prob in zip(CLASS_NAMES, output):
        print(f"{cls}: {prob:.4f}")

    print(f"➡️ Final Prediction: {pred}")

    results.append([img_name, pred])

# Save
df = pd.DataFrame(results, columns=["image_name", "prediction"])
df.to_csv("predictions.csv", index=False)

print("\n=== FINAL RESULTS ===")
print(df)
print("\n✅ Predictions saved to predictions.csv")