"""
=============================================================================
 MODEL EVALUATION CHARTS - SAVED PROJECT METRICS

 Generates evaluation charts directly from saved project artifacts so the
 displayed values match the current project exactly.

 Inputs : metrics.json, model_config.json, loss_history.json, demand_data.csv
 Output : model_evaluation.png

 Run: python generate_model_evaluation.py
=============================================================================
"""

import json
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings('ignore')

PURPLE = '#7c3aed'
LIGHT_PURPLE = '#a78bfa'
GREEN = '#16a34a'
RED = '#dc2626'
AMBER = '#f59e0b'

print("=" * 55)
print("  GENERATING MODEL EVALUATION CHARTS")
print("=" * 55)

print("\nLoading saved project artifacts...")
with open('metrics.json', 'r') as f:
    metrics = json.load(f)

with open('model_config.json', 'r') as f:
    model_config = json.load(f)

with open('loss_history.json', 'r') as f:
    loss_history = json.load(f)

demand = pd.read_csv('demand_data.csv')

mae = float(metrics['mae'])
rmse = float(metrics['rmse'])
mape = float(metrics['mape'])
accuracy = float(metrics.get('accuracy', metrics.get('forecast_accuracy')))

train_losses = loss_history['train_losses']
val_losses = loss_history['val_losses']
features = model_config['features']

print(f"  MAE: {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAPE: {mape:.2f}%")
print(f"  Accuracy: {accuracy:.2f}%")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle(
    'LSTM Model Evaluation Results\n'
    f"Saved project metrics | Epochs trained: {model_config['epochs_trained']} | "
    f"Test samples: {model_config['training_info']['test_samples']:,}",
    fontsize=16, fontweight='bold', y=1.02
)

# Chart 1: metrics bar chart with exact values
ax1 = axes[0, 0]
names = ['MAE', 'RMSE', 'MAPE (%)', 'Accuracy (%)']
vals = [mae, rmse, mape, accuracy]
cols = [PURPLE, '#8b5cf6', AMBER, GREEN]
bars = ax1.bar(names, vals, color=cols, width=0.55, edgecolor='white', linewidth=2)
for bar, val in zip(bars, vals):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        val + max(vals) * 0.02,
        f'{val:.4f}' if val < 50 else f'{val:.2f}',
        ha='center', fontsize=13, fontweight='bold'
    )
ax1.set_ylim(0, max(vals) * 1.25)
ax1.set_title('Evaluation Metrics', fontsize=13, fontweight='bold')
sns.despine(ax=ax1)

# Chart 2: loss curves from saved training history
ax2 = axes[0, 1]
epochs = range(1, len(train_losses) + 1)
ax2.plot(epochs, train_losses, color=PURPLE, linewidth=2, label='Train Loss')
ax2.plot(epochs, val_losses, color=AMBER, linewidth=2, label='Validation Loss')
best_epoch = val_losses.index(min(val_losses)) + 1
ax2.axvline(best_epoch, color=RED, linestyle='--', linewidth=1.5,
            label=f'Best Val Epoch: {best_epoch}')
ax2.text(
    0.98, 0.95,
    f'Final train loss: {train_losses[-1]:.6f}\n'
    f'Best val loss: {min(val_losses):.6f}',
    transform=ax2.transAxes,
    ha='right', va='top', fontsize=9,
    bbox=dict(boxstyle='round', facecolor='white', edgecolor='#d1d5db', alpha=0.9)
)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss (MSE)')
ax2.set_title('Training and Validation Loss', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
sns.despine(ax=ax2)

# Chart 3: feature correlation with target using current saved demand data
ax3 = axes[1, 0]
corr_with_target = (
    demand[features + ['units_sold']]
    .corr(numeric_only=True)['units_sold']
    .drop('units_sold')
    .abs()
    .sort_values()
)
bars = ax3.barh(
    corr_with_target.index,
    corr_with_target.values,
    color=[PURPLE if v > 0.3 else LIGHT_PURPLE for v in corr_with_target.values]
)
for bar, val in zip(bars, corr_with_target.values):
    ax3.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f'{val:.3f}',
             va='center', fontsize=9, fontweight='bold')
ax3.set_xlabel('Absolute Correlation with Demand')
ax3.set_title('Feature Correlation with Target', fontsize=13, fontweight='bold')
sns.despine(ax=ax3)

# Chart 4: project summary panel with exact values
ax4 = axes[1, 1]
ax4.axis('off')
summary_text = (
    "Saved Project Summary\n\n"
    f"Model Type: {model_config['model_type']}\n"
    f"Architecture: {model_config['architecture']}\n"
    f"Input Features: {model_config['input_size']}\n"
    f"Sequence Length: {model_config['seq_length']}\n"
    f"Hidden Size: {model_config['hidden_size']}\n"
    f"Layers: {model_config['num_layers']}\n"
    f"Dropout: {model_config['dropout']}\n"
    f"Epochs Trained: {model_config['epochs_trained']}\n"
    f"Train Samples: {model_config['training_info']['train_samples']:,}\n"
    f"Val Samples: {model_config['training_info']['val_samples']:,}\n"
    f"Test Samples: {model_config['training_info']['test_samples']:,}\n\n"
    "Exact Metrics\n"
    f"MAE: {mae:.4f}\n"
    f"RMSE: {rmse:.4f}\n"
    f"MAPE: {mape:.2f}%\n"
    f"Accuracy: {accuracy:.2f}%"
)
ax4.text(
    0.02, 0.98, summary_text,
    transform=ax4.transAxes,
    va='top', fontsize=11,
    bbox=dict(boxstyle='round', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=1.0)
)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print("\n  Saved: model_evaluation.png")
print(f"\n  Exact metrics used: MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.2f}%, Accuracy={accuracy:.2f}%")
print(f"\n{'=' * 55}")
