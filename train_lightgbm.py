import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import pandas as pd
import re

def clean_text(text):
    return re.sub(r"[^a-zA-Z0-9 ]", "", text.lower())

def train_lightgbm(data_path):
    df = pd.read_csv(data_path)
    df['text'] = df['text'].apply(clean_text)
    
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['text'])
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = lgb.LGBMClassifier()
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    print("LightGBM Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    return model, vectorizer