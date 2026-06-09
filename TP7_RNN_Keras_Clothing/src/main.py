import os
import re
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, GRU, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Suppress warnings
warnings.filterwarnings("ignore")

# Download NLTK data (handles missing resources gracefully)
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except Exception as e:
    print(f"Error downloading NLTK resources: {e}")

# Create outputs folder
os.makedirs("results", exist_ok=True)

# 1. Locate and Load Dataset (Clothing-Review.csv)
def find_file(filename, search_path):
    for root, dirs, files in os.walk(search_path):
        if filename in files:
            return os.path.join(root, filename)
    return None

# Search for the CSV file in the workspace
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
csv_path = find_file("Clothing-Review.csv", workspace_root)

if csv_path is None:
    # If not found, look in current directory
    csv_path = find_file("Clothing-Review.csv", ".")
    
if csv_path is None:
    raise FileNotFoundError("Could not locate 'Clothing-Review.csv' in the workspace. Please check the file path.")

print(f"✅ Loading dataset from: {csv_path}")
data = pd.read_csv(csv_path)
data = data[data['Class Name'].isnull() == False]
print(f"Records loaded: {len(data)}")

# 2. Text Preprocessing
# Set binary target variable: Rating > 3 -> Positive (1), else Negative (0)
data['Target'] = (data['Rating'] > 3).astype(int)

# Fill null titles and reviews with empty space
data['Title'] = data['Title'].fillna("")
data['Review Text'] = data['Review Text'].fillna("")

# Preprocessing helpers
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation & numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Tokenization
    tokens = word_tokenize(text)
    # Remove stopwords and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(cleaned_tokens)

print("Preprocessing text (lemmatizing and removing stopwords)...")
data['Clean_Title'] = data['Title'].apply(preprocess_text)
data['Clean_Review'] = data['Review Text'].apply(preprocess_text)

# FIX CONCATENATION BUG: Concatenate with spaces to prevent words from running together
data['Text'] = data['Clean_Title'] + " " + data['Clean_Review'] + " " + data['Class Name'].astype(str)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    data['Text'], data['Target'], test_size=0.2, random_state=42, stratify=data['Target']
)

# 4. Tokenization and Padding
MAX_WORDS = 10000
MAX_LEN = 80  # Increased from 40 to capture complete review sentences

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

train_seq = tokenizer.texts_to_sequences(X_train)
test_seq = tokenizer.texts_to_sequences(X_test)

train_pad = pad_sequences(train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
test_pad = pad_sequences(test_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# 5. Build Optimized Recurrent Model (Bidirectional GRU)
# GRU is faster than LSTM and less prone to overfitting on small datasets
def build_gru_model():
    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=128, input_length=MAX_LEN),
        SpatialDropout1D(0.3),
        
        # Bidirectional GRU layer (solves SimpleRNN's vanishing gradient issues)
        Bidirectional(GRU(64, return_sequences=True, dropout=0.25, recurrent_dropout=0.2)),
        Bidirectional(GRU(32, dropout=0.25)),
        
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=['accuracy']
    )
    return model

model = build_gru_model()
model.summary()

# 6. Training with Optimizers
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1)
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)

print("\nTraining Bidirectional GRU model...")
history = model.fit(
    train_pad, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.15,
    callbacks=[early_stopping, lr_reducer],
    verbose=1
)

# 7. Plots and Performance Review
print("\nPlotting training performance...")
plt.figure(figsize=(12, 5))

# Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss history')
plt.legend()
plt.grid(True)

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy history')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/training_performance.png", dpi=150)
plt.close()

# Evaluation on test set
print("\nEvaluating model on test dataset...")
eval_metrics = model.evaluate(test_pad, y_test, verbose=1)
print(f"Test Loss: {eval_metrics[0]:.4f} | Test Accuracy: {eval_metrics[1]:.4f}")

with open("results/test_evaluation.txt", "w") as f:
    f.write(f"Test Loss: {eval_metrics[0]:.4f}\nTest Accuracy: {eval_metrics[1]:.4f}\n")

# Single prediction demo
review_text = "This dress fits perfectly and the fabric is extremely soft! Highly recommended."
cleaned_review = preprocess_text(review_text)
seq = tokenizer.texts_to_sequences([cleaned_review])
padded_seq = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

prob = model.predict(padded_seq)[0][0]
sentiment = "Positive" if prob >= 0.5 else "Negative"
print(f"\nReview text: '{review_text}'")
print(f"Predicted Sentiment: {sentiment} (Probability: {prob:.4f})")

print("\n✅ TP7 RNN Keras Clothing Reviews completed. Outputs saved in 'results/'.")
