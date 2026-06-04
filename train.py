import os
import argparse
import logging
from detectron2.utils.logger import setup_logger
setup_logger()

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader

class Trainer(DefaultTrainer):
    """
    Custom Trainer that overrides build_evaluator to perform evaluation on the validation set.
    """
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        os.makedirs(output_folder, exist_ok=True)
        return COCOEvaluator(dataset_name, output_dir=output_folder)

def train_model(data_dir, output_dir, max_iter=1000, batch_size=4, lr=0.0025):
    # Register datasets
    train_json = os.path.join(data_dir, "annotations_train.json")
    val_json = os.path.join(data_dir, "annotations_val.json")
    
    # The image folder is 'data_dir' because the file_name in JSON is relative (e.g., 'images/train/xyz.png')
    register_coco_instances("brain_tumor_train", {}, train_json, data_dir)
    register_coco_instances("brain_tumor_val", {}, val_json, data_dir)
    
    # Configure model
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    
    cfg.DATASETS.TRAIN = ("brain_tumor_train",)
    cfg.DATASETS.TEST = ("brain_tumor_val",)
    
    cfg.DATALOADER.NUM_WORKERS = 4
    
    # Load pre-trained weights
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    
    # Solver options
    cfg.SOLVER.IMS_PER_BATCH = batch_size
    cfg.SOLVER.BASE_LR = lr
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = (int(max_iter * 0.6), int(max_iter * 0.8))  # Decay LR at 60% and 80% steps
    cfg.SOLVER.WARMUP_ITERS = 100
    
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128  # Faster training
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1  # Only 1 class: tumor
    
    # Configure expanded anchor aspect ratios and sizes to support elongated/asymmetric lesions
    # and capture both small satellite nodules and large masses uniformly.
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.25, 0.5, 1.0, 2.0, 4.0]]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[16, 32], [32, 64], [64, 128], [128, 256], [256, 512]]
    
    # Post-Processing NMS Calibration during proposal grouping to collapse redundant anchor grids
    cfg.MODEL.RPN.NMS_THRESH = 0.40
    
    # Upscale mask resolution and increase mask loss weight to prevent over-segmentation
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 28
    cfg.MODEL.ROI_MASK_HEAD.LOSS_WEIGHT = 2.0
    
    # Output directory
    cfg.OUTPUT_DIR = output_dir
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # Evaluation settings
    cfg.TEST.EVAL_PERIOD = 200  # Evaluate every 200 steps
    
    print("Starting training with the following configuration:")
    print(f"  Max Iterations: {cfg.SOLVER.MAX_ITER}")
    print(f"  Batch Size: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"  Base Learning Rate: {cfg.SOLVER.BASE_LR}")
    print(f"  Output directory: {cfg.OUTPUT_DIR}")
    print(f"  CUDA Available: {cfg.MODEL.DEVICE == 'cuda' or 'cuda' in os.environ.get('CUDA_VISIBLE_DEVICES', 'cuda')}")
    
    # Create trainer and start training
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    
    print("\n--- Training Loop Starting ---")
    trainer.train()
    
    # Perform final evaluation
    print("\n--- Training Complete. Running Final Evaluation ---")
    evaluator = COCOEvaluator("brain_tumor_val", output_dir=os.path.join(output_dir, "inference"))
    val_loader = build_detection_test_loader(cfg, "brain_tumor_val")
    results = inference_on_dataset(trainer.model, val_loader, evaluator)
    
    print("\nEvaluation Results:")
    print(results)
    
    # Return trainer and final weights path
    return os.path.join(output_dir, "model_final.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Detectron2 Mask R-CNN for brain tumor detection")
    parser.add_argument("--data-dir", type=str, default="/mnt/c/Users/Dell/.gemini/antigravity/scratch/brain_tumor_detection/data",
                        help="Path to preprocessed data directory containing annotations and images")
    parser.add_argument("--output-dir", type=str, default="/mnt/c/Users/Dell/.gemini/antigravity/scratch/brain_tumor_detection/output",
                        help="Path to save training checkpoints and logs")
    parser.add_argument("--max-iter", type=int, default=1000,
                        help="Max iterations for training (default: 1000)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size per GPU iteration (default: 4)")
    parser.add_argument("--lr", type=float, default=0.0025,
                        help="Base learning rate (default: 0.0025)")
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_iter=args.max_iter,
        batch_size=args.batch_size,
        lr=args.lr
    )
