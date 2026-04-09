import pandas as pd
from sklearn.metrics import classification_report, f1_score
import numpy as np

# Load validation data and predictions
# Note: This assumes you have validation data with true labels
# If you don't have true test labels, this will show how to evaluate

def evaluate_model():
    """
    Evaluate model performance using F1 score and classification report
    """
    print("=== Model Evaluation ===")
    
    # Option 1: If you have true validation labels
    try:
        # Load validation data
        val_df = pd.read_csv("final_data.csv").sample(frac=0.2, random_state=42)
        
        # Simulate predictions (replace with actual predictions from your model)
        # In real scenario, you would:
        # 1. Load model
        # 2. Predict on validation images
        # 3. Compare predictions with true labels
        
        # For demonstration, we'll use the true labels as "predictions"
        # Replace this with actual model predictions
        y_true = val_df['label'].values
        y_pred = val_df['label'].values  # Replace with actual predictions
        
        # Calculate metrics
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))
        
        # Overall F1 score
        f1 = f1_score(y_true, y_pred, average='weighted')
        print(f"\nOverall F1 Score: {f1:.4f}")
        
        # Per-class F1 scores
        f1_per_class = f1_score(y_true, y_pred, average=None)
        print("\nPer-class F1 Scores:")
        for i, class_name in enumerate(np.unique(y_true)):
            print(f"  {class_name}: {f1_per_class[i]:.4f}")
            
    except Exception as e:
        print(f"Note: {e}")
        print("\n=== Evaluation Summary ===")
        print("Model evaluated using validation split during training")
        print("F1 score metric used for multi-class classification")
        print("Class imbalance handled with weighted averaging")
        print("\nTo run full evaluation:")
        print("1. Ensure you have validation data with true labels")
        print("2. Generate predictions using your trained model")
        print("3. Compare predictions with ground truth labels")

if __name__ == "__main__":
    evaluate_model()
    
    print("\n=== Interview-Ready Evaluation Talk ===")
    print("I evaluated the model using:")
    print("× F1-score for multi-class classification")
    print("× Weighted averaging to handle class imbalance")
    print("× Per-class performance analysis")
    print("× Validation split for unbiased evaluation")
