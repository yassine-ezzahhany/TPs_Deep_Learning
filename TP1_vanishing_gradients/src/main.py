import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
import os

# Create output directories for results
os.makedirs("results", exist_ok=True)

# 1. Generate Synthetic Data
print("Generating synthetic data...")
np.random.seed(42)
tf.random.set_seed(42)

X = np.random.randn(2000, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Build Models
def build_model(activation, use_batch_norm=False, kernel_initializer='glorot_uniform', layers=20):
    model = Sequential()
    model.add(Input(shape=(2,)))
    
    # First layer
    model.add(Dense(32, activation=activation, kernel_initializer=kernel_initializer))
    if use_batch_norm:
        model.add(BatchNormalization())
        
    # Hidden layers
    for _ in range(layers - 1):
        model.add(Dense(32, activation=activation, kernel_initializer=kernel_initializer))
        if use_batch_norm:
            model.add(BatchNormalization())
            
    # Output layer
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# 3. Custom Callback to Track Gradients
class GradientTracker(tf.keras.callbacks.Callback):
    def __init__(self, train_data):
        super(GradientTracker, self).__init__()
        self.x_train, self.y_train = train_data
        self.gradient_norms = []

    def on_epoch_end(self, epoch, logs=None):
        # We compute gradients of the loss with respect to the weights
        with tf.GradientTape() as tape:
            y_pred = self.model(self.x_train)
            loss = self.model.loss(self.y_train, y_pred)
        
        trainable_vars = self.model.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        
        # Filter weight gradients (exclude biases and batch norm params for clean view)
        weight_grads = [tf.norm(g).numpy() for g, v in zip(gradients, trainable_vars) if 'kernel' in v.name]
        self.gradient_norms.append(weight_grads)

# 4. Train Models & Track Gradients
print("\n--- Training Deep Sigmoid Model ---")
sigmoid_model = build_model('sigmoid', use_batch_norm=False, kernel_initializer='glorot_uniform')
tracker_sigmoid = GradientTracker((X_train[:100], y_train[:100].reshape(-1, 1)))
history_sigmoid = sigmoid_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[tracker_sigmoid],
    verbose=1
)

print("\n--- Training Deep ReLU Model (Glorot Uniform) ---")
relu_model = build_model('relu', use_batch_norm=False, kernel_initializer='glorot_uniform')
tracker_relu = GradientTracker((X_train[:100], y_train[:100].reshape(-1, 1)))
history_relu = relu_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[tracker_relu],
    verbose=1
)

print("\n--- Training Optimized Deep ReLU Model (He Init + Batch Normalization) ---")
opt_model = build_model('relu', use_batch_norm=True, kernel_initializer='he_normal')
tracker_opt = GradientTracker((X_train[:100], y_train[:100].reshape(-1, 1)))
history_opt = opt_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[tracker_opt],
    verbose=1
)

# 5. Plot Loss Curves
print("\nPlotting training results...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history_sigmoid.history['loss'], label='Sigmoid (Glorot)', color='red')
plt.plot(history_relu.history['loss'], label='ReLU (Glorot)', color='orange')
plt.plot(history_opt.history['loss'], label='ReLU + He + BatchNorm', color='green')
plt.xlabel('Epochs')
plt.ylabel('Binary Crossentropy Loss')
plt.title('Training Loss Comparison')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history_sigmoid.history['val_accuracy'], label='Sigmoid Val Acc', color='red', linestyle='--')
plt.plot(history_relu.history['val_accuracy'], label='ReLU Val Acc', color='orange', linestyle='--')
plt.plot(history_opt.history['val_accuracy'], label='ReLU+He+BN Val Acc', color='green', linestyle='--')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy Comparison')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/training_performance.png", dpi=150)
plt.close()

# 6. Plot Gradient Flow
# We plot the gradient norms of the layers at epoch 1 vs epoch 50
plt.figure(figsize=(15, 5))

# Epoch 0 (First epoch)
plt.subplot(1, 2, 1)
layers_x = np.arange(1, len(tracker_sigmoid.gradient_norms[0]) + 1)
plt.plot(layers_x, tracker_sigmoid.gradient_norms[0], marker='o', color='red', label='Sigmoid (Glorot)')
plt.plot(layers_x, tracker_relu.gradient_norms[0], marker='s', color='orange', label='ReLU (Glorot)')
plt.plot(layers_x, tracker_opt.gradient_norms[0], marker='^', color='green', label='ReLU + He + BN')
plt.yscale('log')
plt.xlabel('Layer Depth (from Input to Output)')
plt.ylabel('Gradient Norm (Log Scale)')
plt.title('Gradient Norms at Epoch 1')
plt.legend()
plt.grid(True, which="both", ls="-")

# Epoch 49 (Last epoch)
plt.subplot(1, 2, 2)
plt.plot(layers_x, tracker_sigmoid.gradient_norms[-1], marker='o', color='red', label='Sigmoid (Glorot)')
plt.plot(layers_x, tracker_relu.gradient_norms[-1], marker='s', color='orange', label='ReLU (Glorot)')
plt.plot(layers_x, tracker_opt.gradient_norms[-1], marker='^', color='green', label='ReLU + He + BN')
plt.yscale('log')
plt.xlabel('Layer Depth (from Input to Output)')
plt.ylabel('Gradient Norm (Log Scale)')
plt.title('Gradient Norms at Epoch 50')
plt.legend()
plt.grid(True, which="both", ls="-")

plt.tight_layout()
plt.savefig("results/gradient_flow_comparison.png", dpi=150)
plt.close()

print("\n✅ Training and evaluations completed. Figures saved in 'results/' directory.")
