# Hybrid Sentiment Analysis (LSTM + LightGBM)

This repository contains code for a **hybrid approach** to sentiment analysis in Roman Urdu, combining:
- **Deep Learning (LSTM)** for sequential language representation.
- **LightGBM** for boosting efficiency and improving accuracy.

## 📂 Structure
- `preprocess.py` → Data cleaning & preprocessing.
- `train_lstm.py` → Train LSTM model.
- `train_lightgbm.py` → Train LightGBM model.
- `hybrid_model.py` → Run both models together.
- `requirements.txt` → Dependencies.
- `dataset.csv` → Sample dataset.
- `results/sample_results.txt` → Evaluation results.

## 🚀 How to Run
```bash
git clone https://github.com/yourusername/roman-urdu-sentiment-lstm-lightgbm.git
cd roman-urdu-sentiment-lstm-lightgbm
pip install -r requirements.txt
python hybrid_model.py
```

📌 A small sample dataset (`dataset.csv`) is included for testing.  
For real experiments, replace with a larger Roman Urdu dataset.

## 📊 Results
See `results/sample_results.txt` for evaluation metrics.  
The hybrid model achieved higher accuracy compared to standalone LSTM or LightGBM.

## 👩‍💻 Author
**Kanwal Mehmood**  
Email: kanwal.mehmood123@gmail.com  
MS in Mechatronics & Control Engineering | BS in Electrical Engineering  
