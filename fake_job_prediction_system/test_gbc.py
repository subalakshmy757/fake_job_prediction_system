from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

try:
    X = ["Job 1", "Job 2 fake", "Job 3 legit"]
    y = [0, 1, 0]
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)
    
    gbc = GradientBoostingClassifier()
    gbc.fit(X_vec, y)
    print("GBC fitted successfully.")
except Exception as e:
    print(f"Error: {e}")
