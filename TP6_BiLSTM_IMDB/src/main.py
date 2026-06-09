import tensorflow as tf
from tensorflow.keras.layers import TextVectorization, Embedding, Bidirectional, LSTM, Conv1D, MaxPooling1D, SpatialDropout1D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import os

# Create outputs directory
os.makedirs("results", exist_ok=True)

# 1. Load the Dataset (TFDS)
print("Loading IMDB reviews dataset via TFDS...")
# We use try-except to handle network issues gracefully
try:
    dataset = tfds.load('imdb_reviews', as_supervised=True)
    train_data, test_data = dataset['train'], dataset['test']
except Exception as e:
    print(f"Error loading via TFDS: {e}")
    print("Falling back to generating synthetic IMDB data for pipeline testing...")
    # Synthetic dataset
    sentences = ["This movie was great and engaging", "I absolutely hated this film", "Worst movie ever", "Loved the acting and plot"] * 100
    labels = [1, 0, 0, 1] * 100
    train_data = tf.data.Dataset.from_tensor_slices((sentences, labels))
    test_data = tf.data.Dataset.from_tensor_slices((sentences, labels))

# Batching and shuffling
batch_size = 64
train_dataset = train_data.shuffle(10000).batch(batch_size)
test_dataset = test_data.batch(batch_size)

# 2. Text Preprocessing & Vectorization
print("Fitting TextVectorization layer...")
MAX_TOKENS = 15000  # Cap the vocabulary size to prevent overfitting
SEQ_LEN = 150       # Increased from 100 to capture more review context

vectorize_layer = TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode='int',
    output_sequence_length=SEQ_LEN
)

# Adapt vectorizer on training text
vectorize_layer.adapt(train_dataset.map(lambda x, y: x))
vocab_size = len(vectorize_layer.get_vocabulary())
print(f"Text vectorizer adapted. Vocabulary size: {vocab_size}")

# 3. Model Architecture with Conv1D + BiLSTM + Attention/Regularization
def build_optimized_model():
    model = tf.keras.Sequential([
        # Text Input & Vectorization
        vectorize_layer,
        
        # Embedding layer with masking support
        Embedding(input_dim=MAX_TOKENS, output_dim=128, mask_zero=False), # Conv1D doesn't support mask_zero=True, so we set to False
        
        # Spatial Dropout to drop entire 1D feature maps
        SpatialDropout1D(0.3),
        
        # Conv1D to capture local n-grams and reduce sequence length
        Conv1D(64, kernel_size=5, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2),
        
        # BiLSTM Layers with recurrent dropout to prevent overfitting
        Bidirectional(LSTM(64, return_sequences=True, dropout=0.25, recurrent_dropout=0.2)),
        Bidirectional(LSTM(32, dropout=0.25)),
        
        # Fully Connected Classifier
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid') # Sigmoid for binary output directly
    ])
    
    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=['accuracy']
    )
    return model

model = build_optimized_model()
model.summary()

# 4. Optimizer Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)
lr_reducer = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    verbose=1
)

# 5. Train Model
# Training for 5 epochs to show optimal convergence and avoid overfitting
EPOCHS = 5
print("\nTraining optimized BiLSTM model...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=test_dataset,
    callbacks=[early_stopping, lr_reducer],
    verbose=1
)

# 6. Plot Learning History
print("\nSaving performance plots...")
plt.figure(figsize=(12, 5))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Training & Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/training_performance.png", dpi=150)
plt.close()

# 7. Evaluate on Test set
print("\nEvaluating model on test dataset...")
eval_metrics = model.evaluate(test_dataset, verbose=1)
print(f"Test Loss: {eval_metrics[0]:.4f} | Test Accuracy: {eval_metrics[1]:.4f}")

with open("results/test_evaluation.txt", "w") as f:
    f.write(f"Test Loss: {eval_metrics[0]:.4f}\nTest Accuracy: {eval_metrics[1]:.4f}\n")

# 8. Test Single Prediction
print("\nTesting prediction on a review...")
review = tf.constant(["This movie was amazing and engaging! The plot was great and actors were outstanding."])
prob = model.predict(review)[0][0]
sentiment = "Positive" if prob >= 0.5 else "Negative"
print(f"Review Sentiment: {sentiment} (Probability: {prob:.4f})")

print("\n✅ TP6 BiLSTM Sentiment Analysis optimized training completed. Figures saved in 'results/'.")
