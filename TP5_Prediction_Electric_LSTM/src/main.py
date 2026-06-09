import os
import urllib.request
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Create directories
os.makedirs("results", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# 1. Download and Extract Dataset
DATASET_PATH = "data/household_power_consumption.txt"
DATASET_ZIP = "data/household_power_consumption.zip"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"

if not os.path.exists(DATASET_PATH):
    print("Dataset not found. Downloading dataset from UCI Repository (approx. 20MB)...")
    try:
        urllib.request.urlretrieve(URL, DATASET_ZIP)
        print("Dataset downloaded successfully. Extracting files...")
        with zipfile.ZipFile(DATASET_ZIP, 'r') as zip_ref:
            zip_ref.extractall("data")
        os.remove(DATASET_ZIP) # Clean up zip file
        print("Extraction completed. Dataset ready!\n")
    except Exception as e:
        print(f"Error downloading or extracting dataset: {e}")
        # If download fails, we fall back to generating synthetic time series to ensure execution doesn't block
        print("Falling back to generating synthetic consumption dataset for execution...")
        date_rng = pd.date_range(start='1/1/2006', end='1/10/2006', freq='min')
        data = pd.DataFrame(date_rng, columns=['datetime'])
        data['Global_active_power'] = np.sin(np.arange(len(data)) * (2 * np.pi / (24 * 60))) + np.random.randn(len(data)) * 0.1
        data['Global_reactive_power'] = 0.1 * np.random.randn(len(data))
        data['Voltage'] = 230 + np.random.randn(len(data))
        data['Global_intensity'] = data['Global_active_power'] * 4.5
        data['Sub_metering_1'] = 0.0
        data['Sub_metering_2'] = 0.0
        data['Sub_metering_3'] = 0.0
else:
    print("✅ Dataset file found.")

# Load data if we didn't generate synthetic data
if 'data' not in locals():
    print("Loading dataset (this may take a moment due to file size ~120MB)...")
    # To run in a reasonable time, we read a subset of the dataset (e.g. 100,000 rows, representing ~2.3 months of data)
    data = pd.read_csv(DATASET_PATH,
                       sep=';',
                       parse_dates={'datetime': ['Date', 'Time']},
                       infer_datetime_format=True,
                       na_values=['?'],
                       nrows=100000,
                       low_memory=False)
    # Drop rows with missing values
    data = data.dropna().reset_index(drop=True)
    print(f"✅ Loaded {len(data):,} records.")

# 2. Feature Engineering & Scaling
print("Adding temporal features...")
data['hour'] = data['datetime'].dt.hour
data['dayofweek'] = data['datetime'].dt.dayofweek
data['month'] = data['datetime'].dt.month
data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)

feature_columns = [
    'Global_active_power', # Target feature
    'Global_reactive_power',
    'Voltage',
    'Global_intensity',
    'Sub_metering_1',
    'Sub_metering_2',
    'Sub_metering_3',
    'hour',
    'is_weekend'
]

# Scale features to [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[feature_columns].values)

# Scaler specifically for the target variable (Global_active_power)
target_scaler = MinMaxScaler()
target_scaler.fit(data[['Global_active_power']])

# 3. Create Sequences
def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, 0]) # Target is Global_active_power (index 0)
    return np.array(X), np.array(y)

SEQ_LENGTH = 60
X_seq, y_seq = create_sequences(scaled_data, SEQ_LENGTH)
print(f"Created sequences: X shape {X_seq.shape} | y shape {y_seq.shape}")

# 4. Train-Validation-Test Split (80% / 10% / 10%)
total_len = len(X_seq)
train_split = int(total_len * 0.8)
val_split = int(total_len * 0.9)

X_train, y_train = X_seq[:train_split], y_seq[:train_split]
X_val, y_val = X_seq[train_split:val_split], y_seq[train_split:val_split]
X_test, y_test = X_seq[val_split:], y_seq[val_split:]

# Convert to PyTorch tensors
train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1))
val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1))

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# 5. Model Definition with Attention Mechanism
class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        # Attention projection
        self.attention = nn.Linear(hidden_size, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x) # shape: (batch, seq_len, hidden_size)
        
        # Calculate attention scores
        scores = self.attention(lstm_out) # shape: (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1) # shape: (batch, seq_len, 1)
        
        # Weighted context representation
        context = torch.sum(lstm_out * weights, dim=1) # shape: (batch, hidden_size)
        out = self.fc(context)
        return out

model = AttentionLSTM(input_size=len(feature_columns)).to(device)
print(model)

# 6. Model Training
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

EPOCHS = 10 # 10 epochs are sufficient for fast demonstration
best_val_loss = float('inf')
history = {'train_loss': [], 'val_loss': []}

print("\nStarting training...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * X_batch.size(0)
        
    avg_train_loss = train_loss / len(train_loader.dataset)
    
    # Validation loop
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item() * X_batch.size(0)
            
    avg_val_loss = val_loss / len(val_loader.dataset)
    scheduler.step(avg_val_loss)
    
    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "results/best_attention_lstm.pth")
        tag = " ← Saving Best Model"
    else:
        tag = ""
        
    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}{tag}")

# Load the best model
model.load_state_dict(torch.load("results/best_attention_lstm.pth"))

# 7. Model Evaluation on Test Dataset
print("\nEvaluating model on test dataset...")
model.eval()
test_preds = []
test_targets = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        test_preds.append(outputs.cpu().numpy())
        test_targets.append(y_batch.numpy())

test_preds = np.concatenate(test_preds, axis=0)
test_targets = np.concatenate(test_targets, axis=0)

# Inverse transform to get actual values
test_preds_real = target_scaler.inverse_transform(test_preds)
test_targets_real = target_scaler.inverse_transform(test_targets)

# Calculate metrics
mae = mean_absolute_error(test_targets_real, test_preds_real)
rmse = np.sqrt(mean_squared_error(test_targets_real, test_preds_real))
r2 = r2_score(test_targets_real, test_preds_real)

print("\nEvaluation Metrics:")
print(f"Mean Absolute Error (MAE): {mae:.4f} kW")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f} kW")
print(f"Coefficient of Determination (R2): {r2:.4f}")

with open("results/metrics_report.txt", "w") as f:
    f.write(f"MAE: {mae:.4f} kW\nRMSE: {rmse:.4f} kW\nR2: {r2:.4f}\n")

# Plot actual vs predicted values
plt.figure(figsize=(15, 6))
plt.plot(test_targets_real[:400], label='Actual Consumption', color='blue', alpha=0.9)
plt.plot(test_preds_real[:400], label='Predicted (Attention LSTM)', color='red', alpha=0.7)
plt.title('Electrical Consumption Time Series Forecasting')
plt.xlabel('Time steps (Minutes)')
plt.ylabel('Global Active Power (kW)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/forecasting_results.png", dpi=150)
plt.close()

# Plot Loss History
plt.figure(figsize=(10, 5))
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.title('Training and Validation Loss history')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(True)
plt.savefig("results/loss_history.png", dpi=150)
plt.close()

print("\n✅ TP5 Forecasting training and evaluations completed. Figures saved in 'results/'.")
