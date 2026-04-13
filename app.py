from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
import os
from predict import predict_image

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    tumor_type, confidence = predict_image(filepath)

    return render_template('index.html',
                           prediction=tumor_type,
                           confidence=confidence,
                           image_path=filepath)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    tumor_type, confidence = predict_image(filepath)

    image_url = url_for('static', filename=f'uploads/{filename}')

    return jsonify({
        'prediction': tumor_type,
        'confidence': float(confidence),
        'image_url': image_url
    })

if __name__ == '__main__':
    app.run(debug=True)
