import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from preprocess import load_and_preprocess

def train_lstm(data_path):
    (X_train, X_test, y_train, y_test), tokenizer = load_and_preprocess(data_path)
    
    model = Sequential([
        Embedding(input_dim=5000, output_dim=128, input_length=100),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=3, batch_size=32)
    
    loss, acc = model.evaluate(X_test, y_test)
    print(f"LSTM Test Accuracy: {acc:.4f}")
    return model, tokenizer