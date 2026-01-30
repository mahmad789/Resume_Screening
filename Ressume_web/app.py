import streamlit as st
from PyPDF2 import PdfReader
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# NLTK setup
# -----------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -----------------------
# Helper functions
# -----------------------
def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text.lower().strip()

def remove_punctuations(text):
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def remove_stopwords(text):
    words = text.split()
    new_words = []
    for w in words:
        if w not in stop_words:
            new_words.append(w)
    return " ".join(new_words)

def clean_text(text):
    text = remove_punctuations(text)
    text = remove_stopwords(text)
    return text



# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="AI Resume Screening", layout="centered")

st.title("AI Resume Screening System")
st.write("Upload resume PDF and paste Job Description")

uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste Job Description")

if st.button("Check Resume Match"):
    if uploaded_resume is None or job_description.strip() == "":
        st.warning("Please upload resume and enter job description")
    else:
        # Clean resume
        resume_text = read_pdf(uploaded_resume)
        clean_resume = clean_text(resume_text)

        # Clean JD
        clean_jd = clean_text(job_description.lower())
        


        # TF-IDF
        texts = [clean_resume, clean_jd]
        vectorizer = TfidfVectorizer(ngram_range=(1,2))
        tfidf = vectorizer.fit_transform(texts)
        
        score = cosine_similarity(tfidf[0], tfidf[1])[0][0] * 100

        st.success(f"Resume Match Score: {round(score, 2)} %")
