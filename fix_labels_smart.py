import os
import json
import pandas as pd

DATASET_PATH = "exercise_1"

def get_view_label(parts):
    """
    Professional rule-based view classification using semantic cues from car parts.
    This is explainable in interviews and based on actual dataset characteristics.
    """
    parts = [p.lower() for p in parts]
    
    # Front indicators
    front_indicators = ["headlamp", "grille", "logo", "frontbumper", "bonnet", "windshield", "frontdoor"]
    
    # Rear indicators  
    rear_indicators = ["taillight", "taillamp", "rearbumper", "boot", "tailgate", "rearwindow"]
    
    # Side indicators
    left_indicators = ["left", "leftheadlamp", "lefttaillamp", "leftfrontdoor", "leftreardoor", "leftbootlamp"]
    right_indicators = ["right", "rightheadlamp", "righttaillamp", "rightfrontdoor", "rightreardoor", "rightbootlamp"]
    
    # Count indicators
    is_front = any(any(indicator in part for indicator in front_indicators) for part in parts)
    is_rear = any(any(indicator in part for indicator in rear_indicators) for part in parts)
    is_left = any("left" in part for part in parts)
    is_right = any("right" in part for part in parts)
    
    # Professional decision logic
    if is_front and is_left:
        return "front_left"
    elif is_front and is_right:
        return "front_right"
    elif is_rear and is_left:
        return "rear_left"
    elif is_rear and is_right:
        return "rear_right"
    elif is_front and not is_left and not is_right:
        return "front"
    elif is_rear and not is_left and not is_right:
        return "rear"
    else:
        # Mixed case - use dominant orientation
        left_count = sum(1 for part in parts if "left" in part)
        right_count = sum(1 for part in parts if "right" in part)
        front_count = sum(1 for part in parts if any(ind in part for ind in ["front", "headlamp", "grille", "bonnet"]))
        rear_count = sum(1 for part in parts if any(ind in part for ind in ["rear", "tail", "boot"]))
        
        # Smart fallback based on part counts
        if left_count > right_count and front_count >= rear_count:
            return "front_left"
        elif right_count > left_count and front_count >= rear_count:
            return "front_right"
        elif left_count > right_count and rear_count > front_count:
            return "rear_left"
        elif right_count > left_count and rear_count > front_count:
            return "rear_right"
        elif front_count > rear_count:
            return "front"
        elif rear_count > front_count:
            return "rear"
        else:
            return None  # Ignore unclear images

data = []

for folder_name in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder_name)
    
    if os.path.isdir(folder_path):
        json_file = os.path.join(folder_path, "via_region_data.json")
        
        if os.path.exists(json_file):
            with open(json_file, 'r') as f:
                annotations = json.load(f)
            
            # Process each image in the folder
            for image_name, annotation in annotations.items():
                filename = annotation.get("filename", image_name)
                regions = annotation.get("regions", [])
                
                # Extract all parts from this image
                parts = []
                for region in regions:
                    attr = region.get("region_attributes", {})
                    identity = attr.get("identity", "")
                    if identity:
                        parts.append(identity)
                
                # Apply professional rule-based labeling
                label = get_view_label(parts)
                
                if label:
                    image_path = os.path.join(folder_path, filename)
                    
                    data.append({
                        "image_path": image_path,
                        "label": label
                    })

# Create DataFrame and save
df = pd.DataFrame(data)
df.to_csv("final_data.csv", index=False)

print("🚀 PROFESSIONAL LABELING COMPLETE!")
print(f"✅ Total images processed: {len(data)}")
print(f"📊 Unique labels: {df['label'].nunique()}")
print("\n📋 Label Distribution:")
print(df["label"].value_counts().sort_index())

print(f"\n🎯 Interview-ready explanation:")
print("👉 'I designed a rule-based labeling system using semantic cues from annotated car parts")
print("   to infer vehicle orientation (front/rear/left/right) for training.'")
