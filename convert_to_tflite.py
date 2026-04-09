# import tensorflow as tf

# # Load trained model
# model = tf.keras.models.load_model("model.h5")

# # Convert to TFLite
# converter = tf.lite.TFLiteConverter.from_keras_model(model)
# tflite_model = converter.convert()

# # Save file
# with open("model.tflite", "wb") as f:
#     f.write(tflite_model)

# print("✅ model.tflite created")


import tensorflow as tf

# ⚠️ IMPORTANT FIX
model = tf.keras.models.load_model("model.h5", compile=False)

# Convert
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ model.tflite created successfully")
