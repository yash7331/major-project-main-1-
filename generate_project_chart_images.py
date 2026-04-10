"""
Generate standalone chart images from current project data.

Outputs:
  - demand_distribution_exact.png
  - evaluation_metrics_exact.png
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


def generate_demand_distribution():
    demand = pd.read_csv('demand_data.csv')
    demand_values = demand['units_sold']
    mean_val = demand_values.mean()
    median_val = demand_values.median()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(demand_values, bins=50, color=PURPLE, edgecolor='white', linewidth=0.5, alpha=0.85)

    ax.axvline(mean_val, color=RED, linewidth=2, linestyle='--', label=f'Mean: {mean_val:.1f} units')
    ax.axvline(median_val, color=GREEN, linewidth=2, linestyle='--', label=f'Median: {median_val:.1f} units')

    ax.text(
        0.98, 0.96,
        f'Exact mean: {mean_val:.4f}\nExact median: {median_val:.4f}',
        transform=ax.transAxes,
        ha='right', va='top',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='#d1d5db', alpha=0.95)
    )

    ax.set_xlabel('Daily Units Sold', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Daily Product Demand', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig('demand_distribution_exact.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()


def generate_evaluation_metrics():
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)

    mae = float(metrics['mae'])
    rmse = float(metrics['rmse'])
    mape = float(metrics['mape'])
    accuracy = float(metrics.get('accuracy', metrics.get('forecast_accuracy')))

    names = ['MAE', 'RMSE', 'MAPE (%)', 'Accuracy (%)']
    vals = [mae, rmse, mape, accuracy]
    cols = [PURPLE, LIGHT_PURPLE, AMBER, GREEN]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(names, vals, color=cols, width=0.6, edgecolor='white', linewidth=2)

    for bar, val in zip(bars, vals):
        label = f'{val:.4f}' if val < 50 else f'{val:.2f}'
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.02,
            label,
            ha='center',
            fontsize=14,
            fontweight='bold'
        )

    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel('Metric Value', fontsize=12)
    ax.set_title('Evaluation Metrics', fontsize=15, fontweight='bold')
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig('evaluation_metrics_exact.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()


if __name__ == '__main__':
    generate_demand_distribution()
    generate_evaluation_metrics()
    print('Saved: demand_distribution_exact.png')
    print('Saved: evaluation_metrics_exact.png')
