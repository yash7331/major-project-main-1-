"""
=============================================================================
 DEMAND FORECASTING & PRICE OPTIMIZATION - MODEL TRAINING
 
 Project : Deep Learning Framework for Demand Forecasting and 
           Dynamic Price Optimization in E-Commerce
 Dataset : amazon.csv (Amazon India product catalog)
 Model   : LSTM Neural Network (PyTorch)
 Output  : Trained model weights, scalers, and evaluation metrics
=============================================================================
"""

# ─────────────────────────────────────────────────────────────
# 1. IMPORT LIBRARIES
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("  DEMAND FORECASTING & PRICE OPTIMIZATION - MODEL TRAINING")
print("=" * 70)


# ─────────────────────────────────────────────────────────────
# 2. DATA LOADING AND CLEANING
# ─────────────────────────────────────────────────────────────

print("\n[STEP 1] Loading amazon.csv dataset...")

df = pd.read_csv('amazon.csv')
print(f"  Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Parse Indian price format (₹1,299 → 1299.0)
def parse_price(price_str):
    """Convert Indian Rupee price string to float."""
    if pd.isna(price_str):
        return 0.0
    return float(str(price_str).replace('₹', '').replace(',', '').strip() or '0')

def parse_rating_count(count_str):
    """Convert rating count string like '24,269' to integer."""
    if pd.isna(count_str):
        return 0
    return int(str(count_str).replace(',', '').strip() or '0')

def parse_discount(disc_str):
    """Convert discount string like '64%' to float 0.64."""
    if pd.isna(disc_str):
        return 0.0
    return float(str(disc_str).replace('%', '').strip() or '0') / 100.0

# Apply cleaning
df['price'] = df['discounted_price'].apply(parse_price)
df['original_price'] = df['actual_price'].apply(parse_price)
df['discount'] = df['discount_percentage'].apply(parse_discount)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3.5)
df['reviews'] = df['rating_count'].apply(parse_rating_count)
df['category'] = df['category'].apply(lambda x: str(x).split('|')[0] if pd.notna(x) else 'Unknown')

# Remove invalid products
df = df[df['price'] > 0].drop_duplicates(subset=['product_id']).reset_index(drop=True)
print(f"  Cleaned dataset: {len(df)} unique products")
print(f"  Categories: {df['category'].nunique()}")
print(f"  Price range: ₹{df['price'].min():.0f} - ₹{df['price'].max():.0f}")


# ─────────────────────────────────────────────────────────────
# 3. SYNTHETIC DEMAND DATA GENERATION
# ─────────────────────────────────────────────────────────────

print("\n[STEP 2] Generating synthetic demand time-series...")
print("  (Real sales data unavailable; using product attributes to simulate)")

np.random.seed(42)
DAYS = 365
from datetime import datetime, timedelta

base_date = datetime(2024, 1, 1)
all_records = []

# Seasonality pattern (Indian festive months get higher demand)
SEASON_MAP = {
    1: 1.15, 2: 0.90, 3: 0.85, 4: 0.88, 5: 0.92, 6: 0.95,
    7: 1.00, 8: 1.05, 9: 1.10, 10: 1.30, 11: 1.40, 12: 1.25
}

# Major Indian holidays (approximate day-of-year)
HOLIDAY_DAYS = [26, 67, 100, 136, 188, 227, 258, 280, 305, 318, 335, 359]

for idx, row in df.iterrows():
    # Base demand proportional to product popularity
    popularity = np.log1p(row['reviews']) * row['rating']
    base_demand = max(5, int(popularity * 2))
    
    for day in range(DAYS):
        current_date = base_date + timedelta(days=day)
        month = current_date.month
        dow = current_date.weekday()
        
        # Compute demand factors
        seasonality = SEASON_MAP[month]
        weekend_boost = 1.15 if dow >= 5 else 1.0
        
        # Random promotions (~15% of days)
        is_promotion = 1 if np.random.random() < 0.15 else 0
        promo_boost = 1.3 if is_promotion else 1.0
        
        # Holiday effect
        is_holiday = 1 if min(abs(day - h) for h in HOLIDAY_DAYS) <= 2 else 0
        holiday_boost = 1.5 if is_holiday else 1.0
        
        # Daily discount variation
        daily_discount = max(0, min(0.9, row['discount'] + 0.1 * is_promotion + np.random.uniform(-0.05, 0.05)))
        
        # Price elasticity effect
        price_ratio = row['price'] / max(row['original_price'], row['price'] + 1)
        elasticity = -1.2 - np.random.uniform(0, 0.5)
        
        # Final demand calculation
        demand = base_demand * seasonality * weekend_boost * promo_boost * holiday_boost
        demand *= (1 + daily_discount * 0.5)
        demand *= np.exp(elasticity * (price_ratio - 0.7))
        demand += np.random.normal(0, max(1, demand * 0.15))  # Add noise
        demand = max(1, int(round(demand)))
        
        # Daily price variation (±5%)
        daily_price = row['price'] * (1 + np.random.uniform(-0.05, 0.05))
        
        all_records.append({
            'product_id': row['product_id'],
            'date': current_date.strftime('%Y-%m-%d'),
            'price': round(daily_price, 2),
            'discount': round(daily_discount, 3),
            'rating': row['rating'],
            'reviews': row['reviews'],
            'units_sold': demand,
            'seasonality_index': round(seasonality, 3),
            'promotion_flag': is_promotion,
            'holiday_flag': is_holiday,
            'day_of_week': dow,
            'month': month,
        })

demand_df = pd.DataFrame(all_records)
print(f"  Generated: {len(demand_df):,} demand records")
print(f"  Date range: {demand_df['date'].min()} to {demand_df['date'].max()}")


# ─────────────────────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

print("\n[STEP 3] Engineering features...")

demand_df = demand_df.sort_values(['product_id', 'date']).reset_index(drop=True)

# Create lag features and rolling statistics for each product
for pid in demand_df['product_id'].unique():
    mask = demand_df['product_id'] == pid
    demand_df.loc[mask, 'lag_demand_1'] = demand_df.loc[mask, 'units_sold'].shift(1).fillna(0)
    demand_df.loc[mask, 'lag_demand_7'] = demand_df.loc[mask, 'units_sold'].shift(7).fillna(0)
    demand_df.loc[mask, 'rolling_mean_7'] = demand_df.loc[mask, 'units_sold'].rolling(7, min_periods=1).mean()
    demand_df.loc[mask, 'rolling_mean_30'] = demand_df.loc[mask, 'units_sold'].rolling(30, min_periods=1).mean()

# List of all input features for the LSTM model
FEATURE_COLS = [
    'price',              # Current product price
    'discount',           # Discount percentage (0-1)
    'rating',             # Product rating (1-5)
    'seasonality_index',  # Monthly seasonality factor
    'promotion_flag',     # Active promotion (0 or 1)
    'holiday_flag',       # Holiday period (0 or 1)
    'day_of_week',        # Day of week (0=Mon, 6=Sun)
    'month',              # Month (1-12)
    'lag_demand_1',       # Previous day's demand
    'lag_demand_7',       # Demand 7 days ago
    'rolling_mean_7',     # 7-day rolling average demand
    'rolling_mean_30',    # 30-day rolling average demand
]

print(f"  Features: {len(FEATURE_COLS)}")
for i, col in enumerate(FEATURE_COLS, 1):
    print(f"    {i:2d}. {col}")


# ─────────────────────────────────────────────────────────────
# 5. DATA PREPARATION FOR LSTM
# ─────────────────────────────────────────────────────────────

print("\n[STEP 4] Preparing data for LSTM training...")

# Use top 50 products by review count for training
product_ids = df.nlargest(50, 'reviews')['product_id'].values
train_data = demand_df[demand_df['product_id'].isin(product_ids)].copy()
print(f"  Training on: {len(product_ids)} products")

# Scale features to 0-1 range using MinMaxScaler
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

all_features = train_data[FEATURE_COLS].values
all_targets = train_data['units_sold'].values.reshape(-1, 1)

scaler_X.fit(all_features)
scaler_y.fit(all_targets)

train_data[FEATURE_COLS] = scaler_X.transform(train_data[FEATURE_COLS])
train_data['units_sold_scaled'] = scaler_y.transform(all_targets)

# Create sequences: Use 30 days of history to predict next day's demand
SEQ_LENGTH = 30

def create_sequences(product_data, seq_length):
    """Create input-output sequences for LSTM from time-series data."""
    features = product_data[FEATURE_COLS].values
    target = product_data['units_sold_scaled'].values
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length])      # 30-day window
        y.append(target[i + seq_length])           # Next day's demand
    return np.array(X), np.array(y)

# Build sequences for all training products
all_X, all_y = [], []
for pid in product_ids:
    prod = train_data[train_data['product_id'] == pid]
    if len(prod) < SEQ_LENGTH + 10:
        continue
    X, y = create_sequences(prod, SEQ_LENGTH)
    all_X.append(X)
    all_y.append(y)

all_X = np.concatenate(all_X)
all_y = np.concatenate(all_y)
print(f"  Total sequences: {len(all_X):,}")
print(f"  Input shape: {all_X.shape} (samples, timesteps, features)")

# Split: 70% Train, 15% Validation, 15% Test
indices = np.random.permutation(len(all_X))
train_end = int(0.70 * len(indices))
val_end = int(0.85 * len(indices))

train_X = all_X[indices[:train_end]]
train_y = all_y[indices[:train_end]]
val_X = all_X[indices[train_end:val_end]]
val_y = all_y[indices[train_end:val_end]]
test_X = all_X[indices[val_end:]]
test_y = all_y[indices[val_end:]]

print(f"  Train: {len(train_X):,} | Validation: {len(val_X):,} | Test: {len(test_X):,}")


# ─────────────────────────────────────────────────────────────
# 6. LSTM MODEL DEFINITION
# ─────────────────────────────────────────────────────────────

print("\n[STEP 5] Building LSTM model...")

class DemandLSTM(nn.Module):
    """
    LSTM Neural Network for Demand Forecasting.
    
    Architecture:
        Input (12 features) → LSTM (2 layers, 64 hidden units)
        → Fully Connected (64→32) → ReLU → Dropout (0.2)
        → Fully Connected (32→1) → Predicted Demand
    """
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(DemandLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer: processes sequential data
        self.lstm = nn.LSTM(
            input_size=input_size,    # Number of input features (12)
            hidden_size=hidden_size,  # Number of LSTM units (64)
            num_layers=num_layers,    # Stacked LSTM layers (2)
            batch_first=True,         # Input shape: (batch, seq, features)
            dropout=dropout           # Dropout between LSTM layers
        )
        
        # Fully connected layers for final prediction
        self.fc1 = nn.Linear(hidden_size, 32)  # 64 → 32
        self.relu = nn.ReLU()                   # Activation function
        self.dropout = nn.Dropout(dropout)       # Regularization
        self.fc2 = nn.Linear(32, 1)             # 32 → 1 (predicted demand)
    
    def forward(self, x):
        """Forward pass: input sequence → predicted demand."""
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take output from last timestep only
        last_output = lstm_out[:, -1, :]
        
        # Pass through fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out.squeeze(-1)

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DemandLSTM(input_size=len(FEATURE_COLS), hidden_size=64, num_layers=2, dropout=0.2)
model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Device: {device}")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Architecture: LSTM(12→64×2) → FC(64→32) → FC(32→1)")


# ─────────────────────────────────────────────────────────────
# 7. PYTORCH DATASET AND DATALOADER
# ─────────────────────────────────────────────────────────────

class DemandDataset(Dataset):
    """PyTorch Dataset for demand forecasting sequences."""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Create data loaders
BATCH_SIZE = 64
train_loader = DataLoader(DemandDataset(train_X, train_y), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(DemandDataset(val_X, val_y), batch_size=BATCH_SIZE)
test_loader = DataLoader(DemandDataset(test_X, test_y), batch_size=BATCH_SIZE)


# ─────────────────────────────────────────────────────────────
# 8. MODEL TRAINING
# ─────────────────────────────────────────────────────────────

print("\n[STEP 6] Training LSTM model...")

# Training configuration
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 10  # Early stopping patience

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
criterion = nn.MSELoss()

best_val_loss = float('inf')
patience_counter = 0
train_losses = []
val_losses = []

print(f"  Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE} | Learning Rate: {LEARNING_RATE}")
print(f"  Optimizer: Adam | Scheduler: ReduceLROnPlateau | Early Stopping: {PATIENCE}")
print()

for epoch in range(EPOCHS):
    # ── Training Phase ──
    model.train()
    epoch_train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()
        
        epoch_train_loss += loss.item() * len(X_batch)
    
    epoch_train_loss /= len(train_X)
    train_losses.append(epoch_train_loss)
    
    # ── Validation Phase ──
    model.eval()
    epoch_val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            predictions = model(X_batch)
            epoch_val_loss += criterion(predictions, y_batch).item() * len(X_batch)
    
    epoch_val_loss /= len(val_X)
    val_losses.append(epoch_val_loss)
    scheduler.step(epoch_val_loss)
    
    # Print progress every 5 epochs
    if (epoch + 1) % 5 == 0:
        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d}/{EPOCHS} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f} | LR: {lr:.6f}")
    
    # ── Early Stopping ──
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        torch.save(model.state_dict(), 'model_demand.pth')
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch+1} (no improvement for {PATIENCE} epochs)")
            break

print(f"\n  Best validation loss: {best_val_loss:.6f}")


# ─────────────────────────────────────────────────────────────
# 9. MODEL EVALUATION
# ─────────────────────────────────────────────────────────────

print("\n[STEP 7] Evaluating model on test set...")

# Load best model
model.load_state_dict(torch.load('model_demand.pth', weights_only=True))
model.eval()

# Get predictions on test set
all_predictions = []
all_actuals = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        preds = model(X_batch)
        all_predictions.extend(preds.cpu().numpy())
        all_actuals.extend(y_batch.numpy())

# Convert back to original scale
predictions = scaler_y.inverse_transform(np.array(all_predictions).reshape(-1, 1)).flatten()
actuals = scaler_y.inverse_transform(np.array(all_actuals).reshape(-1, 1)).flatten()
predictions = np.maximum(predictions, 0)  # Demand can't be negative

# Calculate metrics
mae = np.mean(np.abs(predictions - actuals))
rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
non_zero = actuals > 0
mape = np.mean(np.abs((actuals[non_zero] - predictions[non_zero]) / actuals[non_zero])) * 100
accuracy = 100 - mape

print(f"""
  ┌─────────────────────────────────────────┐
  │         MODEL EVALUATION RESULTS        │
  ├─────────────────────────────────────────┤
  │  MAE  (Mean Absolute Error)  : {mae:8.2f}  │
  │  RMSE (Root Mean Square Err) : {rmse:8.2f}  │
  │  MAPE (Mean Abs % Error)     : {mape:7.2f}%  │
  │  Forecast Accuracy           : {accuracy:7.2f}%  │
  │  Test Samples                : {len(test_X):8,}  │
  └─────────────────────────────────────────┘
""")


# ─────────────────────────────────────────────────────────────
# 10. PRICE OPTIMIZATION ENGINE
# ─────────────────────────────────────────────────────────────

print("[STEP 8] Building price optimization engine...")

def optimize_price(product_row, model, scaler_X, scaler_y, demand_data, feature_cols, seq_length=30):
    """
    Find the revenue-maximizing price for a product.
    
    Revenue = Price × Demand(Price)
    
    Uses price elasticity: Demand changes as price changes.
    Simulates multiple price points to find the optimal one.
    """
    pid = product_row['product_id']
    current_price = product_row['price']
    
    # Get last 30 days of data for this product
    prod_data = demand_data[demand_data['product_id'] == pid].tail(seq_length)
    if len(prod_data) < seq_length:
        return current_price, 0, 0
    
    avg_demand = prod_data['units_sold'].mean()
    
    # Test prices from 85% to 115% of current price
    price_points = np.linspace(current_price * 0.85, current_price * 1.15, 50)
    
    best_revenue = 0
    optimal_price = current_price
    optimal_demand = avg_demand
    
    for test_price in price_points:
        # Price elasticity: how demand changes with price
        price_ratio = test_price / current_price
        
        # Elasticity varies by price tier
        if current_price < 500:
            elasticity = -1.8   # Cheap items: very price-sensitive
        elif current_price < 2000:
            elasticity = -1.5   # Mid-range: moderately sensitive
        elif current_price < 10000:
            elasticity = -1.3   # Premium: less sensitive
        else:
            elasticity = -1.05  # Luxury: least sensitive
        
        predicted_demand = avg_demand * (price_ratio ** elasticity)
        revenue = test_price * predicted_demand
        
        if revenue > best_revenue:
            best_revenue = revenue
            optimal_price = round(test_price, 2)
            optimal_demand = round(predicted_demand, 1)
    
    return optimal_price, optimal_demand, round(best_revenue, 2)

# Test price optimization on a few products
print("\n  Price Optimization Results (sample):")
print(f"  {'Product':<45} {'Current':>10} {'Optimal':>10} {'Change':>8}")
print("  " + "-" * 75)

for _, row in df.head(5).iterrows():
    opt_price, opt_demand, opt_revenue = optimize_price(
        row, model, scaler_X, scaler_y, demand_df, FEATURE_COLS
    )
    change = ((opt_price - row['price']) / row['price']) * 100
    name = str(row['product_name'])[:42]
    print(f"  {name:<45} ₹{row['price']:>8,.0f} ₹{opt_price:>8,.0f} {change:>+6.1f}%")


# ─────────────────────────────────────────────────────────────
# 11. SAVE ALL ARTIFACTS
# ─────────────────────────────────────────────────────────────

print("\n[STEP 9] Saving model artifacts...")

# Save trained model weights
torch.save(model.state_dict(), 'model_demand.pth')
print("  ✓ model_demand.pth (LSTM weights)")

# Save scalers for inference
with open('scaler_X.pkl', 'wb') as f:
    pickle.dump(scaler_X, f)
print("  ✓ scaler_X.pkl (feature scaler)")

with open('scaler_y.pkl', 'wb') as f:
    pickle.dump(scaler_y, f)
print("  ✓ scaler_y.pkl (target scaler)")

# Save model configuration
config = {
    'feature_cols': FEATURE_COLS,
    'seq_length': SEQ_LENGTH,
    'input_size': len(FEATURE_COLS),
    'hidden_size': 64,
    'num_layers': 2,
    'dropout': 0.2,
    'batch_size': BATCH_SIZE,
    'learning_rate': LEARNING_RATE,
}
with open('model_config.json', 'w') as f:
    json.dump(config, f, indent=2)
print("  ✓ model_config.json (model configuration)")

# Save evaluation metrics
metrics = {
    'mae': round(float(mae), 4),
    'rmse': round(float(rmse), 4),
    'mape': round(float(mape), 2),
    'forecast_accuracy': round(float(accuracy), 2),
    'train_samples': len(train_X),
    'val_samples': len(val_X),
    'test_samples': len(test_X),
    'total_products': len(df),
    'total_demand_records': len(demand_df),
}
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("  ✓ metrics.json (evaluation results)")

# Save processed data for the API
demand_df.to_csv('demand_data.csv', index=False)
print("  ✓ demand_data.csv (processed demand data)")

summary = df[['product_id', 'product_name', 'category', 'price', 'original_price', 
               'discount', 'rating', 'reviews']].copy()
summary.to_csv('products_clean.csv', index=False)
print("  ✓ products_clean.csv (product catalog)")

print(f"""
{'=' * 70}
  TRAINING COMPLETE!
  
  Model Accuracy : {accuracy:.1f}%
  Products       : {len(df):,}
  Demand Records : {len(demand_df):,}
  
  Files saved:
    - model_demand.pth    (trained LSTM model)
    - scaler_X.pkl        (feature scaler)
    - scaler_y.pkl        (target scaler)
    - model_config.json   (model configuration)
    - metrics.json        (evaluation metrics)
    - demand_data.csv     (demand time-series)
    - products_clean.csv  (product catalog)
{'=' * 70}
""")
