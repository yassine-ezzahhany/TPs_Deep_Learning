import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import urllib.request

# Create output directories
os.makedirs("results", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# 1. Dataset Acquisition
CSV_PATH = "data/CO2_Emissions_Canada.csv"
# Public raw CSV URL on GitHub containing the Canada CO2 dataset
URL = "https://raw.githubusercontent.com/luisguisado/co2-emissions-canada/main/CO2%20Emissions_Canada.csv"

if not os.path.exists(CSV_PATH):
    print("Dataset not found. Attempting to download Canada CO2 Emissions dataset...")
    try:
        urllib.request.urlretrieve(URL, CSV_PATH)
        print("Dataset downloaded successfully.")
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        print("Generating a synthetic vehicle attributes dataset for execution...")
        # Generate realistic synthetic data if download fails
        np.random.seed(42)
        n_samples = 2000
        engine_size = np.random.uniform(1.0, 6.0, n_samples)
        cylinders = np.round(engine_size * 1.5 + np.random.normal(0, 0.5, n_samples))
        cylinders = np.clip(cylinders, 3, 12)
        
        fuel_type = np.random.choice(['X', 'Z', 'D', 'E'], n_samples, p=[0.5, 0.4, 0.05, 0.05])
        transmission = np.random.choice(['AS', 'AM', 'AV', 'A', 'M'], n_samples)
        
        # Simple linear combination with some noise
        fuel_consumption = engine_size * 2.0 + cylinders * 0.8 + np.random.normal(0, 1.0, n_samples)
        fuel_consumption = np.clip(fuel_consumption, 4.0, 25.0)
        
        co2_emissions = fuel_consumption * 23.5 + np.random.normal(0, 10, n_samples)
        co2_emissions = np.clip(co2_emissions, 100, 450)
        
        df = pd.DataFrame({
            'Engine Size(L)': engine_size,
            'Cylinders': cylinders.astype(int),
            'Transmission': transmission,
            'Fuel Type': fuel_type,
            'Fuel Consumption Comb (L/100 km)': fuel_consumption,
            'CO2 Emissions(g/km)': co2_emissions
        })
        df.to_csv(CSV_PATH, index=False)
        print("Synthetic dataset generated and saved to data/CO2_Emissions_Canada.csv")

# Load data
df = pd.read_csv(CSV_PATH)
print(f"✅ Loaded dataset: {df.shape[0]} records, {df.shape[1]} columns.")

# Define input features and targets
# target: CO2 Emissions(g/km)
# inputs: Engine Size(L), Cylinders, Transmission, Fuel Type, Fuel Consumption Comb (L/100 km)
# Let's map column names dynamically (replacing spaces/accents if needed)
df.columns = [c.strip() for c in df.columns]

X_cols = ['Engine Size(L)', 'Cylinders', 'Transmission', 'Fuel Type', 'Fuel Consumption Comb (L/100 km)']
y_col = 'CO2 Emissions(g/km)'

X = df[X_cols]
y = df[y_col].values.astype(np.float32)

# 2. Data Preprocessing (One-Hot & Scaling)
categorical_features = ['Transmission', 'Fuel Type']
numerical_features = ['Engine Size(L)', 'Cylinders', 'Fuel Consumption Comb (L/100 km)']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X).astype(np.float32)
input_dim = X_processed.shape[1]
print(f"Processed features input dimension: {input_dim}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# 3. PyTorch Dataset & DataLoader
class VehicleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = VehicleDataset(X_train, y_train)
test_dataset = VehicleDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 4. Define MLP Model
class VehicleRegressionMLP(nn.Module):
    def __init__(self, input_dim):
        super(VehicleRegressionMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # No activation at output layer for regression
        )

    def forward(self, x):
        return self.mlp(x)

model = VehicleRegressionMLP(input_dim).to(device)
print(model)

# 5. Model Training
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

EPOCHS = 30
train_losses = []

print("\nStarting training...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
    epoch_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_loss)
    scheduler.step(epoch_loss)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | Train Loss (MSE): {epoch_loss:.4f} | LR: {optimizer.param_groups[0]['lr']}")

# 6. Evaluation
model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        predictions.append(outputs.cpu().numpy())
        actuals.append(targets.numpy())

predictions = np.concatenate(predictions, axis=0)
actuals = np.concatenate(actuals, axis=0)

mse = mean_squared_error(actuals, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(actuals, predictions)

print(f"\nEvaluation Metrics:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f} g/km")
print(f"R-squared Score (R2): {r2:.4f}")

with open("results/metrics_report.txt", "w") as f:
    f.write(f"MSE: {mse:.4f}\nRMSE: {rmse:.4f}\nR2: {r2:.4f}\n")

# Save weights
torch.save(model.state_dict(), "results/mlp_regression_model.pth")

# 7. Plotting
plt.figure(figsize=(12, 5))

# Plot training loss
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train MSE Loss')
plt.title('Training Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()

# Plot actual vs predicted values
plt.subplot(1, 2, 2)
plt.scatter(actuals, predictions, alpha=0.5, color='teal')
plt.plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 'r--', lw=2)
plt.title('Actual vs Predicted CO2 Emissions')
plt.xlabel('Actual CO2 (g/km)')
plt.ylabel('Predicted CO2 (g/km)')
plt.grid(True)

plt.tight_layout()
plt.savefig("results/regression_results.png", dpi=150)
plt.close()

print("\n✅ TP8 Vehicle MLP Regression completed. Results saved in 'results/'.")
