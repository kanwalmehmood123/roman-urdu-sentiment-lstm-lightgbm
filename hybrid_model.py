from train_lstm import train_lstm
from train_lightgbm import train_lightgbm

def hybrid_training(data_path):
    lstm_model, tokenizer = train_lstm(data_path)
    lgbm_model, vectorizer = train_lightgbm(data_path)
    
    print("\n✅ Hybrid Training Complete")
    print("Use LSTM for sequence learning and LightGBM for boosting efficiency.")
    
if __name__ == "__main__":
    hybrid_training("dataset.csv")