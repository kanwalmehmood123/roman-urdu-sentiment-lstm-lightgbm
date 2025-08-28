import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9 ]", "", text)
    text = text.lower()
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

def load_and_preprocess(file_path, max_words=5000, max_len=100):
    df = pd.read_csv(file_path)
    df['text'] = df['text'].apply(clean_text)
    
    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(df['text'])
    
    X = tokenizer.texts_to_sequences(df['text'])
    X = pad_sequences(X, maxlen=max_len)
    y = df['label']
    
    return train_test_split(X, y, test_size=0.2, random_state=42), tokenizer