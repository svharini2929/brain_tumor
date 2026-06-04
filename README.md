# NeuroScan AI - Brain Tumor Detection & Analytics Dashboard

An interactive clinical web application that allows uploading 2D brain MRI scans and executes a fine-tuned **Mask R-CNN** instance segmentation model to localize tumor cores, assess severity levels, and visualize boundary contours in a clean clinical light-themed dashboard.

---

## Technical Stack

* **Machine Learning Layer**: PyTorch, Detectron2, COCO Instance Segmentation (ResNet-50 FPN backbone).
* **Backend Layer**: Flask (Python), OpenCV, NumPy.
* **Frontend UI Layer**: HTML5, CSS3 (Clinical Light Theme palette), Vanilla JavaScript.
* **Environment**: WSL2 (Linux) for deep learning training and execution.

---

## Key Features

1. **Multi-Instance Aggregation**: Sums cumulative detected tumor areas (in $\text{cm}^2$) across the active slice for multi-focal tumor scenarios.
2. **Clinical Severity Scoring**: Categorizes scan severity levels according to total tumor area:
   - **Low**: $<2.0\text{ cm}^2$
   - **Medium**: $2.0\text{-}5.0\text{ cm}^2$
   - **High**: $>5.0\text{ cm}^2$
3. **Collision-Avoidance Measurements**: Renders instance labels dynamically to prevent overlaps when tumor cores are situated in close proximity ($<35\text{px}$ apart).
4. **Oversegmentation Prevention**: Incorporates upscaled mask resolution heads ($28 \times 28$), custom mask loss weights ($2.0$), a strict binarization threshold ($0.75$), and morphological opening (`cv2.MORPH_OPEN` with a 3x3 elliptical kernel) to shave off edge bleeding.
5. **Anchor Grid Calibration**: Expanded anchor aspect ratios (`[[0.25, 0.5, 1.0, 2.0, 4.0]]`) and FPN scale sizes (`[[16, 32], [32, 64], [64, 128], [128, 256], [256, 512]]`) to capture elongated crescent-shaped tumor geometries.
6. **High Recall**: Balanced score thresholds (`0.60`) and expanded RPN proposal limits (`POST_NMS_TOPK_TEST = 2000`) to capture small satellite nodules.

---

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/svharini2929/brain_tumor.git
   cd brain_tumor
   ```

2. **Set up virtual environment & dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/env/activate
   pip install -r requirements.txt
   ```

3. **Run Training**:
   ```bash
   python train.py --max-iter 800
   ```

4. **Launch Flask Server**:
   ```bash
   python app.py
   ```
   Access the clinical dashboard at `http://localhost:5000/`.

---

## Project Structure

* `app.py`: Flask application server and prediction endpoints.
* `train.py`: Detectron2 model config and trainer loop.
* `inference.py`: Model loading, prediction, post-processing metrics, and visual overlay rendering.
* `templates/index.html`: Dashboard template UI.
* `static/css/index.css`: CSS styling (Light Theme).
* `requirements.txt`: Python dependencies configuration.
