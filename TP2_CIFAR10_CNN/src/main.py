import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras import Sequential, layers, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Create outputs folder
os.makedirs("results", exist_ok=True)

# 1. Load and Preprocess Data
print("Loading CIFAR-10 dataset...")
(train_images, train_labels), (test_images, test_labels) = cifar10.load_data()

class_names = ['avion', 'automobile', 'oiseau', 'chat', 'cerf',
               'chien', 'grenouille', 'cheval', 'bateau', 'camion']

# Normalization
train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0

# One-hot encoding of labels
NUM_CLASSES = len(class_names)
train_labels = to_categorical(train_labels, NUM_CLASSES)
test_labels = to_categorical(test_labels, NUM_CLASSES)

# 2. Build the Augmented CNN Model
# Data augmentation layers (active only during fit/training)
data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

def build_improved_cnn():
    model = Sequential()
    model.add(Input(shape=(32, 32, 3)))
    
    # Apply Data Augmentation
    model.add(data_augmentation)
    
    # Block 1
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.2))
    
    # Block 2
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))
    
    # Block 3
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.4))
    
    # Fully Connected classifier
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(NUM_CLASSES, activation='softmax'))
    
    # Optimizer & compilation
    # Lower initial LR for smoother convergence with Adam
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
    )
    return model

model = build_improved_cnn()
model.summary()

# 3. Callbacks for Optimization
lr_reducer = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-6,
    verbose=1
)
early_stopper = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

# 4. Train the Model
# 20 epochs with data augmentation usually achieves ~80%+ accuracy, much higher than original 65%
EPOCHS = 20
BATCH_SIZE = 64

print("\nStarting training...")
history = model.fit(
    train_images, train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(test_images, test_labels),
    callbacks=[lr_reducer, early_stopper],
    verbose=1
)

# 5. Evaluate and Plot Learning Curves
print("\nPlotting learning curves...")
plt.figure(figsize=(18, 5))

# Accuracy curve
plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy curves')
plt.legend()
plt.grid(True)

# Precision curve
plt.subplot(1, 3, 2)
plt.plot(history.history['precision'], label='Train Precision', color='blue')
plt.plot(history.history['val_precision'], label='Val Precision', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Precision')
plt.title('Precision curves')
plt.legend()
plt.grid(True)

# Recall curve
plt.subplot(1, 3, 3)
plt.plot(history.history['recall'], label='Train Recall', color='blue')
plt.plot(history.history['val_recall'], label='Val Recall', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Recall')
plt.title('Recall curves')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150)
plt.close()

# 6. Prediction & Confusion Matrix
print("\nEvaluating model on test set...")
test_predictions = model.predict(test_images)
pred_labels = np.argmax(test_predictions, axis=1)
true_labels = np.argmax(test_labels, axis=1)

# Classification Report
print("\nClassification Report:")
report = classification_report(true_labels, pred_labels, target_names=class_names)
print(report)
with open("results/classification_report.txt", "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(true_labels, pred_labels)
# Normalized matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_normalized,
    annot=True,
    fmt='.2f',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    square=True
)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Normalized Confusion Matrix')
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.close()

print("\n✅ TP2 Custom CNN training, metrics plotting and confusion matrix generated under 'results/' folder.")
