import os
import cv2
import numpy as np
import torch
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import detectron2.modeling.postprocessing

# Monkey-patch detector_postprocess to use a stricter classification confidence threshold (0.75) for pixel mask binarization
_original_detector_postprocess = detectron2.modeling.postprocessing.detector_postprocess

def _custom_detector_postprocess(results, output_height, output_width, mask_threshold=0.5):
    if mask_threshold == 0.5:
        mask_threshold = 0.75
    return _original_detector_postprocess(results, output_height, output_width, mask_threshold)

detectron2.modeling.postprocessing.detector_postprocess = _custom_detector_postprocess

class TumorPredictor:
    def __init__(self, weights_path, config_file="COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml", score_threshold=0.60):
        """
        Initializes the Predictor with model weights and configuration.
        """
        self.cfg = get_cfg()
        self.cfg.merge_from_file(model_zoo.get_config_file(config_file))
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1  # 1 class: tumor
        self.cfg.MODEL.WEIGHTS = weights_path
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_threshold
        self.cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Aggressive NMS thresholds to eliminate overlapping/empty bounding box artifacts and regional bleeding
        self.cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.30
        self.cfg.MODEL.RPN.NMS_THRESH = 0.40
        self.cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 2000
        
        # Configure expanded anchor aspect ratios and sizes to support elongated/asymmetric lesions
        # and capture both small satellite nodules and large masses uniformly.
        self.cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.25, 0.5, 1.0, 2.0, 4.0]]
        self.cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16, 32], [32, 64], [64, 128], [128, 256], [256, 512]]
        
        # Upscale mask resolution head to 28x28 to capture finer spatial boundaries
        self.cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
        
        print(f"Loading Mask R-CNN model on device: {self.cfg.MODEL.DEVICE}")
        self.predictor = DefaultPredictor(self.cfg)
        
        # Setup mock metadata for visualization
        self.metadata = MetadataCatalog.get("brain_tumor_val")
        self.metadata.set(thing_classes=["tumor"])

    def predict(self, image_path, output_path=None, pixel_spacing_mm=1.0):
        """
        Runs inference on an MRI image, calculates metrics, overlays results, and saves the output.
        Returns:
            dict containing:
                - detected: "YES" / "NO"
                - size_cm2: float (tumor area in cm^2)
                - max_diameter_cm: float (max bounding box dimension in cm)
                - severity: "Low" / "Medium" / "High" / "N/A"
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")
            
        height, width = img.shape[:2]
        
        # Check if the image is grayscale (all three channels are identical)
        b, g, r = cv2.split(img)
        diff_bg = np.mean(np.abs(b.astype(float) - g.astype(float)))
        diff_gr = np.mean(np.abs(g.astype(float) - r.astype(float)))
        is_grayscale = bool((diff_bg < 2.0) and (diff_gr < 2.0))
        
        # Run inference
        outputs = self.predictor(img)
        instances = outputs["instances"].to("cpu")
        
        # Filter detections
        if len(instances) == 0:
            # Save original image if no tumor detected
            if output_path:
                cv2.imwrite(output_path, img)
            return {
                "detected": "NO",
                "tumorArea": 0.0,
                "max_diameter_cm": 0.0,
                "severity": "Low",
                "is_grayscale": is_grayscale
            }
            
        # Extract predictions
        pred_masks = instances.pred_masks.numpy()  # [N, H, W] bool
        pred_boxes = instances.pred_boxes.tensor.numpy()  # [N, 4] float
        scores = instances.scores.numpy()  # [N] float
        
        # Post-process masks: Apply morphological opening using a small kernel to shave off diffuse background bleeding
        opened_masks = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for mask in pred_masks:
            opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            opened_masks.append(opened.astype(bool))
        pred_masks = np.array(opened_masks)
        
        # Refine bounding boxes to wrap strictly around the active mask boundaries
        refined_boxes = []
        for mask, box in zip(pred_masks, pred_boxes):
            y_indices, x_indices = np.where(mask)
            if len(y_indices) > 0 and len(x_indices) > 0:
                x1_m = float(x_indices.min())
                y1_m = float(y_indices.min())
                x2_m = float(x_indices.max())
                y2_m = float(y_indices.max())
                refined_boxes.append([x1_m, y1_m, x2_m, y2_m])
            else:
                refined_boxes.append(box.tolist())
        pred_boxes = np.array(refined_boxes, dtype=np.float32)
        
        # Create a single combined mask for visualization
        combined_mask = np.zeros((height, width), dtype=np.uint8)
        
        # Bounding box scaling to reference 256x256 grid to prevent sizing bugs on high-res uploads
        x_scale = 256.0 / width
        y_scale = 256.0 / height
        
        for mask in pred_masks:
            combined_mask = np.maximum(combined_mask, mask.astype(np.uint8))
            
        # Physical metrics calculation:
        # Assuming pixel spacing in reference width/height (256x256) is 1mm per pixel
        # 1 pixel length = 0.1 cm
        # 1 pixel area = 0.01 cm^2
        pixel_area_cm2 = (pixel_spacing_mm / 10.0) ** 2
        pixel_len_cm = pixel_spacing_mm / 10.0
        
        # Aggregate the areas of all detected tumor instances
        total_size_cm2 = 0.0
        max_box_dim_ref = 0.0
        
        for idx, (mask, box) in enumerate(zip(pred_masks, pred_boxes)):
            # Resize mask to reference size (256x256) to count physical pixels
            mask_256 = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
            inst_size_cm2 = round(np.sum(mask_256) * pixel_area_cm2, 2)
            total_size_cm2 += inst_size_cm2
            
            # Box dimensions
            x1, y1, x2, y2 = box
            w_ref = (x2 - x1) * x_scale
            h_ref = (y2 - y1) * y_scale
            max_box_dim_ref = max(max_box_dim_ref, w_ref, h_ref)
            
        size_cm2 = round(total_size_cm2, 2)
        max_diameter_cm = round(max_box_dim_ref * pixel_len_cm, 2)
        
        # Classify severity based on total aggregated tumor area (to account for multi-focal tumors):
        # Small (< 2.0 cm^2) -> Low
        # Medium (2.0 - 5.0 cm^2) -> Medium
        # Large (> 5.0 cm^2) -> High
        if size_cm2 < 2.0:
            severity = "Low"
        elif 2.0 <= size_cm2 <= 5.0:
            severity = "Medium"
        else:
            severity = "High"
            
        # Draw custom visual overlay
        overlay = img.copy()
        
        # Define neon pink/red color for tumor overlay
        tumor_color = (0, 0, 255)  # BGR Red
        
        # 1. Draw semi-transparent fill for tumor region
        overlay[combined_mask > 0] = tumor_color
        alpha = 0.35  # Opacity
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        # 2. Draw sharp contour boundaries
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (50, 50, 255), 2)  # Bright red outline
        
        # 3. Draw bounding boxes and text labels
        occupied_rects = []
        for idx, (box, score) in enumerate(zip(pred_boxes, scores)):
            x1, y1, x2, y2 = map(int, box)
            
            # Draw yellow bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)
            
            # Calculate instance size relative to 256x256 reference
            mask_inst = pred_masks[idx]
            mask_inst_256 = cv2.resize(mask_inst.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
            inst_size_cm2 = round(np.sum(mask_inst_256) * pixel_area_cm2, 2)
            
            # Draw pill badge label with boundary checks to prevent clipping
            label = f"Tumor {score:.2f} | Area: {inst_size_cm2} cm2"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            
            # Use dynamic padding for the background rectangle width
            box_width = label_w + 14  # Extra padding to prevent right edge clipping
            
            # Keep label within horizontal boundaries
            text_x = x1
            if text_x + box_width > width:
                text_x = width - box_width - 10  # Leave a 10px safety margin on the right
            text_x = max(0, text_x)
            
            # Calculate default label origin (above the box) using offset
            offset = 4
            text_y = y1 - offset
            bg_y1 = y1 - label_h - 8
            bg_y2 = y1
            
            # Check for Y-coordinate proximity with previous instances (< 35 pixels apart)
            shift_below = False
            for prev_idx in range(idx):
                prev_box = pred_boxes[prev_idx]
                prev_y1 = prev_box[1]
                if abs(y1 - prev_y1) < 35:
                    shift_below = True
                    break
                    
            # Boundary check: shift below if it overflows the top of the image frame
            if bg_y1 < 0:
                shift_below = True
                
            if shift_below:
                # Dynamically shift underneath the lower boundary box (y2 + offset)
                text_y = y2 + label_h + offset
                bg_y1 = y2
                bg_y2 = y2 + label_h + 8
                
                # If it exceeds the bottom frame boundary, draw inside the box frame
                if bg_y2 > height:
                    text_y = y1 + label_h + offset
                    bg_y1 = y1
                    bg_y2 = y1 + label_h + 8
                    
            # Ensure coordinates are integers
            bg_y1, bg_y2 = int(bg_y1), int(bg_y2)
            occupied_rects.append((text_x, bg_y1, text_x + box_width, bg_y2))
            
            # Draw label background
            cv2.rectangle(img, (text_x, bg_y1), (text_x + box_width, bg_y2), (0, 255, 255), -1)
            # Draw label text
            cv2.putText(img, label, (text_x + 7, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)
            
        # Save output image
        if output_path:
            cv2.imwrite(output_path, img)
            
        return {
            "detected": "YES",
            "tumorArea": size_cm2,
            "max_diameter_cm": max_diameter_cm,
            "severity": severity,
            "is_grayscale": is_grayscale
        }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run tumor detection inference on an MRI slice")
    parser.add_argument("--image", type=str, required=True, help="Path to input MRI slice image")
    parser.add_argument("--output", type=str, default="output_prediction.png", help="Path to save output visualization image")
    parser.add_argument("--weights", type=str, default="/mnt/c/Users/Dell/.gemini/antigravity/scratch/brain_tumor_detection/output/model_final.pth",
                        help="Path to trained model weights (.pth)")
    
    args = parser.parse_args()
    
    predictor = TumorPredictor(weights_path=args.weights)
    results = predictor.predict(image_path=args.image, output_path=args.output)
    
    print("\nInference Results:")
    for k, v in results.items():
        print(f"  {k}: {v}")
