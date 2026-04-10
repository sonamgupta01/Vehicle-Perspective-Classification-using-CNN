Vehicle View Classification Project

---

OVERVIEW
This project classifies vehicle images into 6 categories based on viewing angle:
front, front_left, front_right, rear, rear_left, rear_right.

A CNN model is trained on labeled data and converted into a TFLite model for fast inference.

---

DATASET PREPARATION
The dataset contains images with JSON annotations.
Labels are generated using vehicle parts such as headlamp, grille, taillight, etc.

Example logic:

* Headlamp + left → front_left
* Taillight + right → rear_right

This helps convert raw annotations into meaningful classes.

---

DATA AUGMENTATION

* Images resized to 224x224
* Pixel values normalized (0–1)
* Applied:

  * Rotation
  * Horizontal flip
  * Zoom

---

MODEL USED
A CNN (Sequential model) is used:

Conv2D → MaxPooling
Conv2D → MaxPooling
Flatten → Dense → Dropout → Dense

* Input: 224x224x3
* Output: 6 classes (Softmax)
* Optimizer: Adam
* Loss: Categorical Crossentropy

---

TRAINING DETAILS

* Epochs: 5
* Batch size: 32
* Train/Validation split: 80/20
* Class weights used to handle imbalance

---

MODEL CONVERSION
The trained model (.h5) is converted into TFLite format using TensorFlow Lite converter.
This reduces size and makes it suitable for fast inference.

---

INFERENCE PIPELINE
test_predict.py:

* Reads images from test_images/
* Preprocesses images
* Uses TFLite model for prediction
* Outputs results in predictions.csv

---

DELIVERABLES INCLUDED

1. Inference pipeline:

   * test_predict.py
   * model.tflite

2. Training & preprocessing:

   * colab_file.ipynb
   * clean_data generation code

3. Logs:

   * Training outputs (screenshots from Colab)

4. Final Output 

   * predictions.csv

4. Documentation:

   * This readme.txt file

---

MODEL FILES

Due to large file size, model files are not included in the repository.

Download here:
final_data.csv: https://drive.google.com/file/d/1kEGEOleqNxRvH13YaHwjOvGOsd05Vau7/view?usp=sharing
model.h5: https://drive.google.com/file/d/1kEGEOleqNxRvH13YaHwjOvGOsd05Vau7/view?usp=sharing
model.tflite: https://drive.google.com/file/d/1Vyjnfk0lau2qsrFqoq8kBym32B2WuqVj/view?usp=sharing

---

SETUP INSTRUCTIONS (FIRST TIME)

1. Create virtual environment
   python -m venv venv

2. Activate environment
   Windows:
   .\venv\Scripts\activate

3. Install dependencies
   pip install tensorflow pandas scikit-learn opencv-python

4. Place required files:

* model.tflite
* test_images folder

---

HOW TO RUN (EVERY TIME)

1. Activate environment
   .\venv\Scripts\activate

2. Add test images into test_images/

3. Run prediction
   python test_predict.py

4. Check output
   predictions.csv

---

IMPORTANT NOTE

The evaluator must be able to run test_predict.py directly.
Ensure:

* model.tflite is present
* test_images folder exists

---

PROJECT FILE STRUCTURE

* colab_file.ipynb → training
* test_predict.py → inference
* convert_to_tflite.py → conversion
* evaluate.py → evaluation
* final_data.csv → dataset
* test_images/ → test inputs
* predictions.csv → output

---

FINAL NOTE

This project focuses on solving class imbalance and building a deployable model using TFLite.
It is designed to work on real-world vehicle images efficiently.

---
