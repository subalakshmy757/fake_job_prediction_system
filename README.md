Fake Job Post Prediction Using Machine Learning

A Machine Learning based web application that detects fraudulent job postings in online recruitment platforms.
The system analyzes job descriptions using Natural Language Processing (NLP) techniques and predicts whether the job post is Real or Fake.

This project helps reduce online recruitment scams by automatically identifying suspicious job postings.

Project Overview

Online job portals have significantly simplified the recruitment process. However, the rise of online hiring platforms has also led to an increase in fraudulent job postings, where scammers attempt to deceive job seekers.

This project uses Machine Learning algorithms and NLP techniques to classify job postings as fraudulent or legitimate.

The system processes job descriptions, extracts textual features using TF-IDF vectorization, and applies trained machine learning models to perform classification.

Features

• Detects fake job postings using Machine Learning
• Uses NLP techniques to analyze job descriptions
• Web-based interface using Flask
• Supports multiple ML algorithms for comparison
• User-friendly UI built with HTML, CSS, Bootstrap, and JavaScript
• Provides prediction results instantly

Machine Learning Algorithms Used

The following classification algorithms were implemented:

• MLP Classifier (Multi-Layer Perceptron)
• Passive Aggressive Classifier
• Gradient Boosting Classifier
• K-Nearest Neighbors (KNN)

These models are trained on a dataset of job postings to identify patterns that indicate fraudulent listings.

Natural Language Processing Techniques

The system uses several NLP preprocessing techniques:

• Text Cleaning
• Tokenization
• Stopword Removal
• TF-IDF Vectorization

These techniques convert raw job description text into numerical features suitable for machine learning models.

Tech Stack
Programming Language

Python

Web Framework

Flask

Frontend

HTML
CSS
Bootstrap
JavaScript

Machine Learning Libraries

Scikit-learn
Pandas
NumPy
Matplotlib

Development Tools

VS Code / PyCharm
Git & GitHub

System Architecture

The workflow of the system is as follows:

User inputs job description text

Text preprocessing is applied

TF-IDF vectorization converts text to numerical features

Machine learning model analyzes the features

Model predicts whether the job post is Real or Fake

Result is displayed on the web interface

Project Structure
Fake-Job-Post-Prediction/
│
├── dataset/
│   └── fake_job_postings.csv
│
├── models/
│   └── trained_model.pkl
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   ├── index.html
│   ├── upload.html
│   ├── predict.html
│   └── result.html
│
├── preprocessing.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
Installation

Clone the repository:

git clone https://github.com/yourusername/fake-job-post-prediction.git

Navigate to the project directory:

cd fake-job-post-prediction
Create Virtual Environment
python -m venv venv

Activate the environment:

Windows
venv\Scripts\activate
Linux / Mac
source venv/bin/activate
Install Dependencies
pip install -r requirements.txt
Run the Application

Start the Flask server:

python app.py

Open the browser and go to:

http://127.0.0.1:5000
Dataset

The dataset used for training contains job postings labeled as fraudulent or legitimate.

Typical features include:

• Job title
• Job description
• Company profile
• Location
• Requirements
• Benefits

Dataset Source: Kaggle Fake Job Postings Dataset.

Model Training

To retrain the machine learning models:

python train_model.py

This will preprocess the dataset, train the classifiers, and save the trained model.

Screenshots
Home Page

Displays project introduction and navigation.

Upload Dataset Page

Allows uploading job posting data.

Prediction Page

User enters job description for analysis.

Result Page

Displays prediction result (Real / Fake).

Future Enhancements

• Deep learning models for improved accuracy
• Integration with real-time job portals
• Browser extension for detecting fake jobs
• API service for recruitment platforms
• Real-time scam detection system

Applications

• Job portals (LinkedIn, Indeed, etc.)
• Recruitment platforms
• HR systems
• Fraud detection systems

Conclusion

This project demonstrates how Machine Learning and NLP techniques can be used to detect fraudulent job postings. The system provides an automated and scalable approach to combat online recruitment scams.
