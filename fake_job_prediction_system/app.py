import os
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session, send_file
from werkzeug.utils import secure_filename
from train_model import train_and_evaluate, predict_job
from utils import extract_job_from_url, create_pdf_report
import json

app = Flask(__name__)
app.secret_key = 'super_secret_fake_job'
app.config['UPLOAD_FOLDER'] = 'dataset'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static/reports', exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'dataset' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['dataset']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file and file.filename.endswith('.csv'):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded_dataset.csv')
            file.save(filepath)
            return redirect(url_for('preview'))
        else:
            flash('Please upload a valid CSV file.', 'danger')
            return redirect(request.url)
    return render_template('upload.html')

@app.route('/preview')
def preview():
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded_dataset.csv')
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        # Convert to HTML
        table_html = df.head(100).to_html(classes='table table-dark table-striped table-hover', index=False)
        return render_template('preview.html', table_html=table_html)
    else:
        flash("No dataset found. Please upload one.", 'warning')
        return redirect(url_for('upload'))

@app.route('/train', methods=['POST'])
def train():
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded_dataset.csv')
    if not os.path.exists(filepath):
        return jsonify({"success": False, "message": "Dataset not found. Please upload first."})
    success, msg = train_and_evaluate(filepath)
    return jsonify({"success": success, "message": msg})

@app.route('/prediction', methods=['GET'])
def prediction():
    models_available = os.path.exists('models/model.pkl')
    return render_template('prediction.html', models_available=models_available)

@app.route('/training_status')
def training_status():
    status_file = 'models/status.json'
    if os.path.exists(status_file):
        try:
            with open(status_file, 'r') as f:
                data = json.load(f)
            return jsonify(data)
        except Exception:
            return jsonify({"message": "Reading status...", "progress": 0})
    return jsonify({"message": "Initializing...", "progress": 0})

@app.route('/predict_result', methods=['POST'])
def predict_result():
    input_data = request.form.to_dict()
    model_name = input_data.get('model', 'best')
    
    if 'model' in input_data:
        del input_data['model']

    prediction = predict_job(input_data, model_name)
    
    # Handle error messages properly instead of showing false "Legitimate" alerts
    if isinstance(prediction, dict) and 'error' in prediction:
        flash(prediction['error'], 'danger')
        return redirect(url_for('prediction'))
    
    session['last_prediction'] = {
        'input_data': input_data,
        'prediction': prediction
    }
    
    return render_template('result.html', input_data=input_data, prediction=prediction)

@app.route('/live_prediction', methods=['GET', 'POST'])
def live_prediction():
    if request.method == 'POST':
        url = request.form.get('job_url')
        if url:
            extracted_text = extract_job_from_url(url)
            if extracted_text:
                input_data = {'description': extracted_text, 'url': url}
                prediction = predict_job(input_data, 'best')
                session['last_prediction'] = {
                    'input_data': input_data,
                    'prediction': prediction
                }
                return render_template('result.html', input_data=input_data, prediction=prediction)
            else:
                flash("Could not extract text from the URL.", 'danger')
                return redirect(request.url)
    return render_template('live_prediction.html')

@app.route('/dashboard')
def dashboard():
    metrics_file = 'models/metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        return render_template('dashboard.html', metrics=metrics)
    else:
        flash("Models not trained yet. Please upload dataset and train models.", 'warning')
        return redirect(url_for('upload'))

@app.route('/download_pdf')
def download_pdf():
    last_pred = session.get('last_prediction')
    if last_pred:
        filepath = os.path.join('static', 'reports', 'prediction_report.pdf')
        create_pdf_report(last_pred['input_data'], last_pred['prediction'], filepath)
        return send_file(filepath, as_attachment=True)
    else:
        flash("No recent prediction found.", 'warning')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(silent=True, force=True)
    if not data:
        return jsonify({"error": "Request must be JSON"}), 400
    
    job_desc = data.get('job_description', '')
    
    if not job_desc:
        return jsonify({"error": "Missing job_description"}), 400
        
    input_data = {'description': job_desc}
    prediction = predict_job(input_data, 'best')
    
    if isinstance(prediction, dict) and 'error' in prediction:
        return jsonify({"error": prediction['error']}), 500
        
    return jsonify({"prediction": prediction})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
