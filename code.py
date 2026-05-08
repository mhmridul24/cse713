import os
import json
import cv2
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split

# --- Configuration ---
INPUT_DIR = 'C:/Users/User/Desktop/Bangla_HWTR_CNN/dataset'
BASE_OUTPUT_DIR = 'C:/Users/User/Desktop/Bangla_HWTR_CNN/output'
TARGET_SIZE = (128, 64)  # Width, Height
AUGMENT_COUNT = 3

def resize_with_padding(img, target_size):
    """Resizes while keeping aspect ratio and padding with white."""
    tw, th = target_size
    h, w = img.shape[:2]
    scale = min(tw/w, th/h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    canvas = np.full((th, tw), 255, dtype=np.uint8) # White background
    x_offset = (tw - new_w) // 2
    y_offset = (th - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

def apply_augmentation(img):
    """Applies random rotation, shifting, scaling, and noise."""
    h, w = img.shape[:2]
    
    # 1. Random Rotation (±5° to ±10°)
    angle = random.uniform(5, 10) * random.choice([-1, 1])
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    
    # 2. Random Shifting (5-10 px)
    tx = random.randint(5, 10) * random.choice([-1, 1])
    ty = random.randint(5, 10) * random.choice([-1, 1])
    T = np.float32([[1, 0, tx], [0, 1, ty]])
    img = cv2.warpAffine(img, T, (w, h), borderValue=255)
    
    # 3. Scaling (0.9x to 1.1x)
    scale = random.uniform(0.9, 1.1)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = resize_with_padding(img, TARGET_SIZE) # Re-normalize size after scaling
    
    # 4. Gaussian Noise
    noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    return img

# --- Main Processing Loop ---
all_data = []

# 1. Match Image and JSON
for file_name in os.listdir(INPUT_DIR):
    if file_name.endswith('.json'):
        base_name = os.path.splitext(file_name)[0]
        json_path = os.path.join(INPUT_DIR, file_name)
        img_path = os.path.join(INPUT_DIR, base_name + ".jpg")
        
        if not os.path.exists(img_path): continue

        img = cv2.imread(img_path)
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 2 & 3. Extract labels, coords, and Crop
        for i, shape in enumerate(data['shapes']):
            label = shape['label']
            pts = shape['points'] #
            
            x1, y1 = int(pts[0][0]), int(pts[0][1])
            x2, y2 = int(pts[1][0]), int(pts[1][1])
            
            # Ensure coordinates are within image bounds
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0: continue

            # 6. Grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            
            # 7. Resize with aspect ratio
            final_img = resize_with_padding(gray, TARGET_SIZE)
            
            word_id = f"{base_name}_word_{i:05d}.png"
            all_data.append({'image_name': word_id, 'label': label, 'image': final_img})

# 8. Split Dataset (80/10/10)
train, temp = train_test_split(all_data, test_size=0.2, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

def save_and_augment(dataset_list, folder_name, augment=False):
    dest_path = os.path.join(BASE_OUTPUT_DIR, folder_name)
    os.makedirs(dest_path, exist_ok=True)
    records = []

    for item in dataset_list:
        # Save Original
        cv2.imwrite(os.path.join(dest_path, item['image_name']), item['image'])
        records.append({'image_name': item['image_name'], 'label': item['label']})
        
        # 9. Augmentation (Training only)
        if augment:
            for a in range(AUGMENT_COUNT):
                aug_img = apply_augmentation(item['image'])
                aug_name = f"aug_{a}_{item['image_name']}"
                cv2.imwrite(os.path.join(dest_path, aug_name), aug_img)
                records.append({'image_name': aug_name, 'label': item['label']})
    
    # 5. Create CSV
    pd.DataFrame(records).to_csv(os.path.join(BASE_OUTPUT_DIR, f"{folder_name}.csv"), index=False)

# Execute final saving
save_and_augment(train, 'train', augment=True)
save_and_augment(val, 'val')
save_and_augment(test, 'test')

print("Dataset creation complete!")