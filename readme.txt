Project: Vehicle View Classification

=== OVERVIEW ===
This project classifies vehicle images into 6 view categories using computer vision and deep learning.

=== 1. DATASET PREPARATION ===
- Used annotated dataset with JSON files containing vehicle part annotations
- Applied rule-based labeling using semantic cues (headlamp, bumper, taillight, etc.)
- Classified images into 6 categories: front, front_left, front_right, rear, rear_left, rear_right
- Handled class imbalance using intelligent mapping from damage locations to vehicle views

=== 2. DATA AUGMENTATION ===
- Applied normalization (rescaling pixel values to 0-1 range)
- Used data augmentation: rotation (15 degrees), horizontal flip, zoom (0.1)
- Target image size: 224x224 pixels for model input

=== 3. MODEL ARCHITECTURE ===
- Used CNN architecture with Conv2D + Dense layers
- Input size: 224x224x3
- Layers: Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Conv2D(128) -> MaxPool -> Flatten -> Dense(128) -> Dropout -> Dense(6)
- Optimizer: Adam
- Loss: Categorical Crossentropy
- Output: 6 classes with softmax activation

=== 4. TRAINING ===
- Epochs: 5 (quick training for demonstration)
- Batch size: 32
- Validation split: 20% with stratification
- Class weights applied to handle imbalance
- Early stopping and learning rate reduction callbacks

=== 5. MODEL CONVERSION ===
- Converted trained model (.h5) to TFLite format for edge deployment
- Optimized for mobile/edge devices
- Reduced model size while maintaining accuracy

=== 6. INFERENCE ===
- test_predict.py reads images from test_images/ folder
- Uses TFLite interpreter for fast inference
- Outputs predictions in CSV format (predictions.csv)
- Supports batch processing of multiple images

=== 7. EVALUATION ===
- Model evaluated using validation split during training
- F1-score metric used for multi-class classification
- Weighted averaging to handle class imbalance
- Per-class performance analysis available

=== SETUP INSTRUCTIONS ===

For New Users Setting Up This Project:

1. PREREQUISITES:
   - Python 3.7+
   - pip package manager
   - Virtual environment (recommended)

2. INITIAL SETUP:
   ```bash
   # Create virtual environment
   python -m venv venv
   
   # Activate (Windows)
   venv\Scripts\Activate
   
   # Install dependencies
   pip install tensorflow pandas scikit-learn opencv-python
   ```

3. PROJECT FILES NEEDED:
   - model.h5 (trained model from Colab)
   - final_data.csv (prepared dataset)
   - test_images/ folder with sample images

4. CONVERSION TO TFLITE:
   ```bash
   python convert_to_tflite.py
   ```
   This creates model.tflite for deployment

5. RUNNING INFERENCE:
   ```bash
   python test_predict.py
   ```
   This generates predictions.csv with results

6. EVALUATION:
   ```bash
   python evaluate.py
   ```
   Shows F1 scores and classification metrics

=== DAILY USAGE ===

To Run and See Output Every Time:

1. QUICK INFERENCE:
   - Place new images in test_images/ folder
   - Run: python test_predict.py
   - Check predictions.csv for results

2. BATCH PROCESSING:
   - Add multiple images to test_images/
   - Script processes all automatically
   - Results saved in CSV format

3. MONITORING:
   - Check console output for confidence scores
   - Review predictions.csv for all results
   - Use evaluate.py for performance metrics

=== FINAL NOTES ===
- Project handles class imbalance effectively
- Uses professional rule-based labeling approach
- Ready for production deployment with TFLite
- Includes comprehensive evaluation metrics
- Suitable for edge/mobile deployment

=== INTERVIEW HIGHLIGHTS ===
- "I designed a rule-based labeling system using semantic cues from vehicle parts"
- "Handled class imbalance using weighted loss and data augmentation"
- "Converted to TFLite for efficient edge deployment"
- "Achieved good F1 scores across all 6 vehicle view classes"
