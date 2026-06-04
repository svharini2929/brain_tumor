import os
import json
import argparse
import numpy as np
import nibabel as nib
import cv2
import random
from tqdm import tqdm

def normalize_slice(img_slice):
    """
    Clips outliers at the 99th percentile and performs min-max normalization.
    """
    non_zero = img_slice[img_slice > 0]
    if len(non_zero) == 0:
        return np.zeros_like(img_slice, dtype=np.uint8)
    p99 = np.percentile(non_zero, 99)
    img_slice = np.clip(img_slice, 0, p99)
    
    min_val = img_slice.min()
    max_val = img_slice.max()
    if max_val - min_val > 0:
        normalized = (img_slice - min_val) / (max_val - min_val) * 255.0
    else:
        normalized = np.zeros_like(img_slice)
    return normalized.astype(np.uint8)

def mask_to_polygons(mask):
    """
    Converts a binary mask to COCO polygon format and bounding box.
    """
    # Find contours
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    bboxes = []
    
    for contour in contours:
        # Simplify contour to reduce polygon points
        epsilon = 0.005 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) < 3:
            continue  # Need at least 3 points for a polygon
            
        poly = approx.flatten().tolist()
        polygons.append(poly)
        
        # Calculate bounding box (x, y, w, h)
        x, y, w, h = cv2.boundingRect(contour)
        bboxes.append([x, y, w, h])
        
    return polygons, bboxes

def process_brats_dataset(data_dir, output_dir, num_subjects=50, target_size=(256, 256), min_tumor_area=100):
    print(f"Loading subjects from: {data_dir}")
    
    # Get all training subject folders
    all_subjects = sorted([
        f for f in os.listdir(data_dir) 
        if os.path.isdir(os.path.join(data_dir, f)) and f.startswith("BraTS20_")
    ])
    
    # Limit number of subjects if requested
    if num_subjects > 0 and num_subjects < len(all_subjects):
        all_subjects = all_subjects[:num_subjects]
        
    print(f"Processing a subset of {len(all_subjects)} subjects...")
    
    # Subject-level split to prevent data leakage
    shuffled_subjects = list(all_subjects)
    random.seed(42)
    random.shuffle(shuffled_subjects)
    split_idx = int(len(shuffled_subjects) * 0.85)
    train_subjects = shuffled_subjects[:split_idx]
    val_subjects = shuffled_subjects[split_idx:]
    print(f"Train subjects: {len(train_subjects)}, Val subjects: {len(val_subjects)}")
    
    # Setup folders
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        
    # Categories for COCO
    categories = [{"id": 1, "name": "tumor", "supercategory": "lesion"}]
    
    # Process train and validation splits
    for split, subjects in [('train', train_subjects), ('val', val_subjects)]:
        print(f"\nProcessing {split} split...")
        coco_output = {
            "images": [],
            "annotations": [],
            "categories": categories
        }
        
        image_id = 1
        annotation_id = 1
        
        for subject in tqdm(subjects):
            subj_dir = os.path.join(data_dir, subject)
            
            # Paths to modality volumes
            flair_path = os.path.join(subj_dir, f"{subject}_flair.nii")
            t1ce_path = os.path.join(subj_dir, f"{subject}_t1ce.nii")
            t2_path = os.path.join(subj_dir, f"{subject}_t2.nii")
            seg_path = os.path.join(subj_dir, f"{subject}_seg.nii")
            
            # Check files exist
            if not (os.path.exists(flair_path) and os.path.exists(t1ce_path) and 
                    os.path.exists(t2_path) and os.path.exists(seg_path)):
                print(f"Warning: Modalities missing for subject {subject}. Skipping.")
                continue
                
            # Load NIfTI volumes
            flair_vol = nib.load(flair_path).get_fdata()
            t1ce_vol = nib.load(t1ce_path).get_fdata()
            t2_vol = nib.load(t2_path).get_fdata()
            seg_vol = nib.load(seg_path).get_fdata()
            
            # The spatial shape is typically (240, 240, 155)
            height, width, depth = seg_vol.shape
            
            # Process each axial slice (depth axis)
            for z in range(depth):
                seg_slice = seg_vol[:, :, z]
                
                # Combine tumor labels (1, 2, 4) into a binary mask
                binary_mask = (seg_slice > 0).astype(np.uint8)
                
                # Filter out slices with no/very small tumor region
                if np.sum(binary_mask) < min_tumor_area:
                    continue
                    
                # Extract and normalize modalities
                flair_norm = normalize_slice(flair_vol[:, :, z])
                t1ce_norm = normalize_slice(t1ce_vol[:, :, z])
                t2_norm = normalize_slice(t2_vol[:, :, z])
                
                # Multimodal fusion: stack FLAIR (R), T1ce (G), T2 (B)
                rgb_slice = np.stack([flair_norm, t1ce_norm, t2_norm], axis=-1)
                
                # Resize image and mask to target size
                rgb_resized = cv2.resize(rgb_slice, target_size, interpolation=cv2.INTER_LINEAR)
                mask_resized = cv2.resize(binary_mask, target_size, interpolation=cv2.INTER_NEAREST)
                
                # Get COCO annotations from mask
                polygons, bboxes = mask_to_polygons(mask_resized)
                
                if not polygons:
                    continue  # Skip if no valid polygons could be extracted
                    
                # Save slice image
                img_filename = f"{subject}_slice_{z}.png"
                img_path = os.path.join(output_dir, 'images', split, img_filename)
                cv2.imwrite(img_path, rgb_resized)
                
                # Add image info to COCO
                coco_output["images"].append({
                    "id": image_id,
                    "file_name": os.path.join('images', split, img_filename),
                    "height": target_size[1],
                    "width": target_size[0]
                })
                
                # Add annotations
                for poly, bbox in zip(polygons, bboxes):
                    area = float(cv2.contourArea(np.array(poly).reshape(-1, 2)))
                    coco_output["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,  # 1 is tumor
                        "segmentation": [poly],
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0
                    })
                    annotation_id += 1
                    
                image_id += 1
                
        # Save COCO JSON file
        json_path = os.path.join(output_dir, f"annotations_{split}.json")
        with open(json_path, 'w') as f:
            json.dump(coco_output, f, indent=4)
        print(f"Saved {split} annotations to {json_path} (Images: {len(coco_output['images'])}, Annotations: {len(coco_output['annotations'])})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BraTS 2020 dataset for Mask R-CNN training")
    parser.add_argument("--data-dir", type=str, default="/mnt/c/Users/Dell/Downloads/archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData",
                        help="Path to BraTS training data directory")
    parser.add_argument("--output-dir", type=str, default="/mnt/c/Users/Dell/.gemini/antigravity/scratch/brain_tumor_detection/data",
                        help="Output preprocessed data directory")
    parser.add_argument("--num-subjects", type=int, default=40,
                        help="Number of subjects to process (default 40 for training prototype)")
    parser.add_argument("--size", type=int, default=256,
                        help="Resize target width/height (default 256)")
    parser.add_argument("--min-area", type=int, default=100,
                        help="Minimum tumor pixel area to include slice (default 100)")
    
    args = parser.parse_args()
    
    process_brats_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_subjects=args.num_subjects,
        target_size=(args.size, args.size),
        min_tumor_area=args.min_area
    )
