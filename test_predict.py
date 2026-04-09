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

# CRITICAL: Must match Colab training exactly
# From Colab: class_names = sorted(labels.unique())
CLASS_NAMES = ['front', 'front_left', 'front_right', 'rear', 'rear_left', 'rear_right']

# Test folder
TEST_FOLDER = "test_images"

results = []

print("=== VEHICLE VIEW PREDICTION ===")

for img_name in os.listdir(TEST_FOLDER):
    img_path = os.path.join(TEST_FOLDER, img_name)

    # Skip non-image files
    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    # Read image
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"Error reading image: {img_name}")
        continue

    # Resize to match training (224x224)
    img = cv2.resize(img, (224, 224))
    
    # Normalize to 0-1 range (same as training)
    img = img / 255.0
    
    # Add batch dimension and convert to float32
    img = np.expand_dims(img, axis=0).astype(np.float32)

    # Predict
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    # Get prediction
    predicted_index = np.argmax(output[0])
    pred = CLASS_NAMES[predicted_index]
    confidence = float(output[0][predicted_index])

    # Show all probabilities for debugging
    print(f"\nImage: {img_name}")
    print("Probabilities:")
    for i, (class_name, prob) in enumerate(zip(CLASS_NAMES, output[0])):
        print(f"  {class_name}: {prob:.4f}")
    print(f"Predicted: {pred} (confidence: {confidence:.4f})")

    results.append([img_name, pred])

# Save output
df = pd.DataFrame(results, columns=["image_name", "prediction"])
df.to_csv("predictions.csv", index=False)

print(f"\n=== FINAL RESULTS ===")
print(df)
print(f"\nPredictions saved to predictions.csv")
