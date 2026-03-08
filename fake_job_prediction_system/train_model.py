import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import joblib
import json
import os
import hashlib
from utils import clean_text

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# PyTorch Imports (Soft dependency fallback not needed as requirements explicitly demands it, but good practice)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

def get_device():
    if HAS_TORCH and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def update_status(message, progress=0, models_dir='models'):
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, 'status.json'), 'w') as f:
        json.dump({'message': message, 'progress': progress}, f)

def get_file_hash(filepath):
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()
    except Exception:
        return None

if HAS_TORCH:
    class FakeJobMLP(nn.Module):
        def __init__(self, input_dim):
            super(FakeJobMLP, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
            
        def forward(self, x):
            return self.network(x)

    class PyTorchModelWrapper:
        def __init__(self, input_dim, device=None, epochs=10, batch_size=64):
            self.device = device if device else get_device()
            self.model = FakeJobMLP(input_dim).to(self.device)
            self.epochs = epochs
            self.batch_size = batch_size
            
        def fit(self, X, y):
            # Convert sparse to dense if needed
            if hasattr(X, "toarray"):
                X = X.toarray()
            
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_tensor = torch.FloatTensor(y.values if isinstance(y, pd.Series) else y).unsqueeze(1).to(self.device)
            
            dataset = TensorDataset(X_tensor, y_tensor)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            criterion = nn.BCELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=0.001)
            
            self.model.train()
            for epoch in range(self.epochs):
                for batch_X, batch_y in loader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
            return self
            
        def predict(self, X):
            if hasattr(X, "toarray"):
                X = X.toarray()
            X_tensor = torch.FloatTensor(X).to(self.device)
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(X_tensor)
                predictions = (outputs >= 0.5).float().cpu().numpy().flatten()
            return predictions

def train_and_evaluate(dataset_path='dataset/uploaded_dataset.csv', models_dir='models'):
    update_status("Starting training process...", 5)
    
    # 1. Dataset Caching Check
    current_hash = get_file_hash(dataset_path)
    hash_file = os.path.join(models_dir, 'dataset_hash.txt')
    
    if current_hash and os.path.exists(hash_file) and os.path.exists(os.path.join(models_dir, 'model.pkl')):
        with open(hash_file, 'r') as f:
            saved_hash = f.read().strip()
        if saved_hash == current_hash:
            update_status("Dataset unchanged. Using cached models.", 100)
            return True, "Dataset unchanged. Using previously trained models to save time!"

    update_status("Loading and inspecting dataset...", 10)
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        update_status(f"Error: {str(e)}", 100)
        return False, str(e)

    if 'fraudulent' not in df.columns:
        update_status("Error: Missing target column.", 100)
        return False, "Dataset must contain 'fraudulent' column."

    if 'description' not in df.columns: df['description'] = ""
    if 'title' not in df.columns: df['title'] = ""

    update_status("Pre-processing text data...", 20)
    df.fillna('', inplace=True)
    df['text'] = df['title'].astype(str) + " " + df['description'].astype(str)
    
    # Apply clean text logic (parallel processing pandas apply equivalent)
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    X = df['cleaned_text']
    y = df['fraudulent'].apply(lambda x: 1 if str(x).lower() in ['1', 'true', 'yes', 't', 'y'] else 0)

    update_status("Extracting TF-IDF Features...", 35)
    # n_jobs optimization not standard in TfidfVectorizer, but reducing max_features speeds it up
    vectorizer = TfidfVectorizer(max_features=5000, norm='l2')
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
    
    device = get_device()
    use_gpu_xgb = device.type == 'cuda'
    
    models = {
        'PassiveAggressiveClassifier': PassiveAggressiveClassifier(max_iter=50, random_state=42, n_jobs=-1),
        'KNN Classifier': KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    }
    
    # Add XGBoost with GPU if available
    xgb_params = {
        'n_estimators': 150, 
        'random_state': 42,
        'n_jobs': -1
    }
    if use_gpu_xgb:
        xgb_params['tree_method'] = 'hist'
        xgb_params['device'] = 'cuda'
        
    models['GradientBoostingClassifier'] = xgb.XGBClassifier(**xgb_params)
    
    # Add PyTorch if available
    if HAS_TORCH:
        models['MLP Classifier'] = PyTorchModelWrapper(input_dim=5000, device=device)

    metrics = {}
    best_model_name = None
    best_model = None
    best_f1 = -1

    total_models = len(models)
    base_progress = 40
    progress_step = int(50 / total_models)

    for i, (name, model) in enumerate(models.items()):
        current_prog = base_progress + (i * progress_step)
        
        gpu_tag = " (GPU)" if (name == 'GradientBoostingClassifier' and use_gpu_xgb) or (name == 'MLP Classifier' and device.type == 'cuda') else " (CPU)"
        update_status(f"Training {name}{gpu_tag}...", current_prog)
        
        # XGBoost handles sparse matrices in latest versions, but let's be safe if user has strict constraints
        if name == 'MLP Classifier' or name == 'GradientBoostingClassifier':
            pass # MLP internally converts, XGBoost handles sparse matrices out of box
            
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        cm_list = cm.tolist()
        if len(cm_list) == 1:
            cm_list = [[cm_list[0][0], 0], [0, 0]]
            
        metrics[name] = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'confusion_matrix': cm_list
        }
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    metrics['best_model'] = best_model_name

    update_status("Saving models and generating metrics...", 95)
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the PyTorch model state correctly if it's the best model
    if best_model_name == 'MLP Classifier' and HAS_TORCH:
        torch.save(best_model.model.state_dict(), os.path.join(models_dir, 'mlp_model.pt'))
        # Save a dummy wrapper for structural compatibility
        joblib.dump('PytorchModel', os.path.join(models_dir, 'model.pkl'))
    else:
        joblib.dump(best_model, os.path.join(models_dir, 'model.pkl'))
        
    joblib.dump(vectorizer, os.path.join(models_dir, 'vectorizer.pkl'))
    
    for name, model in models.items():
        filename = name.replace(' ', '_').lower() + '.pkl'
        if name == 'MLP Classifier' and HAS_TORCH:
            torch.save(model.model.state_dict(), os.path.join(models_dir, 'mlp_weights.pt'))
            joblib.dump('PytorchModel', os.path.join(models_dir, filename))
        else:
            joblib.dump(model, os.path.join(models_dir, filename))

    with open(os.path.join(models_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    if current_hash:
        with open(hash_file, 'w') as f:
            f.write(current_hash)

    update_status("Training completed successfully!", 100)
    return True, f"Training finished! Best Model: {best_model_name} (F1: {best_f1:.4f})"

def load_model(model_name='best'):
    models_dir = 'models'
    try:
        vectorizer = joblib.load(os.path.join(models_dir, 'vectorizer.pkl'))
        
        filename = 'model.pkl' if model_name == 'best' else model_name.replace(' ', '_').lower() + '.pkl'
        model_handle = joblib.load(os.path.join(models_dir, filename))
        
        # Determine if it's PyTorch
        if isinstance(model_handle, str) and model_handle == 'PytorchModel':
            if HAS_TORCH:
                device = get_device()
                wrapper = PyTorchModelWrapper(input_dim=len(vectorizer.vocabulary_), device=device)
                weight_file = 'mlp_model.pt' if model_name == 'best' else 'mlp_weights.pt'
                wrapper.model.load_state_dict(torch.load(os.path.join(models_dir, weight_file), map_location=device))
                wrapper.model.eval()
                return wrapper, vectorizer
            else:
                raise Exception("PyTorch required to load this model.")
        else:
            return model_handle, vectorizer
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def predict_job(input_data, model_name='best'):
    model, vectorizer = load_model(model_name)
    if not model or not vectorizer:
        return {"error": "Missing strictly trained models. Please train first."}
        
    title = str(input_data.get('title', ''))
    description = str(input_data.get('description', ''))
    text = title + " " + description
    
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    
    try:
        if isinstance(model, xgb.XGBClassifier) or hasattr(model, 'network'):
            # Some specific bounds for PyTorch and XGBoost
            prediction = model.predict(vec)
            pred_val = prediction[0]
        else:
            prediction = model.predict(vec)
            pred_val = prediction[0]
            
        return "Fraudulent" if int(pred_val) == 1 else "Legitimate"
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    train_and_evaluate()
