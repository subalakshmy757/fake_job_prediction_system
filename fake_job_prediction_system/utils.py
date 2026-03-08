import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import requests
from bs4 import BeautifulSoup
from fpdf import FPDF
import os

# Download necessary NLTK data quietly
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except Exception:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except Exception:
        nltk.download('stopwords', quiet=True)

download_nltk_data()
STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Tokenization
    tokens = word_tokenize(text)
    # Remove stopwords
    tokens = [word for word in tokens if word not in STOPWORDS]
    return ' '.join(tokens)

def extract_job_from_url(url):
    try:
        # Mocking User-Agent to prevent 403 Forbidden
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            # Extract text from meaningful tags
            paragraphs = soup.find_all(['p', 'div', 'li', 'span', 'h1', 'h2', 'h3'])
            text = ' '.join([p.get_text(separator=' ') for p in paragraphs])
            # A bit of cleanup
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
        else:
            return ""
    except Exception as e:
        print(f"Error extracting URL: {e}")
        return ""

def create_pdf_report(input_data, prediction, filepath):
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Fake Job Prediction Report", ln=True, align='C')
    pdf.ln(10)
    
    # Context
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Prediction Result:", ln=True)
    pdf.set_font("Arial", '', 12)
    # Red for fraudulent, Green for legitimate
    if str(prediction).lower() == "fraudulent":
        pdf.set_text_color(200, 0, 0)
        suggestions = ["Avoid sharing personal or financial information.", "Research the company completely."]
    else:
        pdf.set_text_color(0, 150, 0)
        suggestions = ["Verify employer contact details", "Avoid paying for interviews or training", "Research the company"]
        
    pdf.cell(200, 10, txt=str(prediction).upper(), ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(5)
    
    # Suggestions
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Suggestions:", ln=True)
    pdf.set_font("Arial", '', 12)
    for sug in suggestions:
        text_val = "- " + sug
        pdf.multi_cell(0, 10, txt=text_val.encode('latin-1', 'replace').decode('latin-1'))
    pdf.ln(10)
    
    # Summary of inputs
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Input Details:", ln=True)
    pdf.set_font("Arial", '', 10)
    for key, value in input_data.items():
        val_str = str(value)
        if key == 'description':
            val_str = val_str[:300] + "..." if len(val_str) > 300 else val_str
            text_val = f"{key.capitalize()}:\n{val_str}\n\n"
        else:
            text_val = f"{key.replace('_', ' ').capitalize()}: {val_str}\n"
        # multi_cell might crash on very long words without spaces. using write handles it better
        pdf.write(6, text_val.encode('latin-1', 'replace').decode('latin-1'))
            
    pdf.output(filepath)
    return filepath
