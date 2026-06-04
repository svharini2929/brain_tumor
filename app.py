import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from inference import TumorPredictor

app = Flask(__name__)

# Configure directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
PREDICT_FOLDER = os.path.join(BASE_DIR, 'static', 'predictions')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PREDICT_FOLDER'] = PREDICT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load trained predictor
WEIGHTS_PATH = os.path.join(BASE_DIR, 'output', 'model_final.pth')
if not os.path.exists(WEIGHTS_PATH):
    print(f"Warning: Model weights not found at {WEIGHTS_PATH}. Predicting might fail.")
    predictor = None
else:
    predictor = TumorPredictor(weights_path=WEIGHTS_PATH)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if predictor is None:
        return jsonify({"success": False, "error": "Model weights file not found on the server."}), 500
        
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part in the request"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected for uploading"}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Append unique prefix to avoid caching issues
        import time
        unique_name = f"{int(time.time())}_{filename}"
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        file.save(filepath)
        
        output_filepath = os.path.join(app.config['PREDICT_FOLDER'], unique_name)
        
        try:
            # Run inference
            results = predictor.predict(filepath, output_filepath)
            
            # Formulate response
            return jsonify({
                "success": True,
                "detected": results["detected"],
                "tumorArea": results["tumorArea"],
                "max_diameter_cm": results["max_diameter_cm"],
                "severity": results["severity"],
                "is_grayscale": results.get("is_grayscale", False),
                "original_url": f"/static/uploads/{unique_name}",
                "predicted_url": f"/static/predictions/{unique_name}"
            })
            
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
            
    else:
        return jsonify({"success": False, "error": "Allowed file types are png, jpg, jpeg"}), 400

if __name__ == '__main__':
    # Listen on all interfaces so it can be accessed from Windows host via localhost:5000
    app.run(host='0.0.0.0', port=5000, debug=True)
