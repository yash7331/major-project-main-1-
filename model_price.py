"""
=============================================================================
 PRICE OPTIMIZATION MODEL
 
 This file replaces model_price.pkl
 Instead of a binary file, the pricing logic is in readable Python code.
 
 Revenue = Price × Demand(Price)
 Demand changes with price based on elasticity:
    Demand(p) = Base_Demand × (p / current_price) ^ elasticity
 
 The model finds the price that maximizes revenue.
=============================================================================
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────
# PRICE ELASTICITY MODEL
# ─────────────────────────────────────────────────────────────

# Price elasticity of demand by product price tier
# Cheaper products are more price-sensitive (higher elasticity)
# Expensive products are less price-sensitive (lower elasticity)

ELASTICITY_TABLE = {
    'budget':    {'max_price': 500,    'elasticity': -1.8},   # ₹0-500
    'economy':   {'max_price': 2000,   'elasticity': -1.5},   # ₹500-2000
    'mid_range': {'max_price': 10000,  'elasticity': -1.3},   # ₹2000-10000
    'premium':   {'max_price': 30000,  'elasticity': -1.15},  # ₹10000-30000
    'luxury':    {'max_price': float('inf'), 'elasticity': -1.05},  # ₹30000+
}


def get_elasticity(price):
    """
    Get price elasticity based on product price tier.
    
    Elasticity = % change in demand / % change in price
    
    Examples:
        ₹299 cable     → elasticity = -1.8 (very sensitive)
        ₹1,499 earbuds → elasticity = -1.5 (moderately sensitive)
        ₹4,999 watch   → elasticity = -1.3 (less sensitive)
        ₹24,999 TV     → elasticity = -1.15 (low sensitivity)
        ₹77,990 TV     → elasticity = -1.05 (least sensitive)
    """
    for tier, info in ELASTICITY_TABLE.items():
        if price <= info['max_price']:
            return info['elasticity']
    return -1.05


def calculate_demand(base_demand, current_price, new_price):
    """
    Calculate predicted demand at a new price point.
    
    Formula: New_Demand = Base_Demand × (New_Price / Current_Price) ^ Elasticity
    
    Args:
        base_demand   : Average daily demand at current price
        current_price : Current product price (₹)
        new_price     : Proposed new price (₹)
    
    Returns:
        Predicted demand at the new price
    """
    elasticity = get_elasticity(current_price)
    price_ratio = new_price / current_price
    new_demand = base_demand * (price_ratio ** elasticity)
    return max(1.0, new_demand)


def calculate_revenue(price, demand):
    """
    Calculate revenue.
    Revenue = Price × Demand
    """
    return price * demand


def find_optimal_price(current_price, base_demand, min_pct=0.85, max_pct=1.15, n_points=50):
    """
    Find the price that maximizes revenue.
    
    Tests prices from 85% to 115% of current price and returns
    the price point with highest Revenue = Price × Demand(Price).
    
    Args:
        current_price : Current product price (₹)
        base_demand   : Average daily demand at current price
        min_pct       : Minimum price as fraction of current (default 0.85 = 85%)
        max_pct       : Maximum price as fraction of current (default 1.15 = 115%)
        n_points      : Number of price points to test
    
    Returns:
        dict with optimal_price, predicted_demand, expected_revenue, 
        and the full price-revenue curve data
    """
    # Generate price range to test
    min_price = current_price * min_pct
    max_price = current_price * max_pct
    price_points = np.linspace(min_price, max_price, n_points)
    
    # Calculate revenue at each price point
    revenues = []
    demands = []
    
    for price in price_points:
        demand = calculate_demand(base_demand, current_price, price)
        revenue = calculate_revenue(price, demand)
        revenues.append(round(revenue, 2))
        demands.append(round(demand, 1))
    
    # Find the price with maximum revenue
    best_index = np.argmax(revenues)
    optimal_price = round(float(price_points[best_index]), 2)
    optimal_demand = demands[best_index]
    max_revenue = revenues[best_index]
    
    # Revenue at current (fixed) price for comparison
    fixed_revenue = round(current_price * base_demand, 2)
    
    # Revenue improvement percentage
    improvement = round(((max_revenue - fixed_revenue) / fixed_revenue) * 100, 2)
    
    return {
        'current_price': current_price,
        'optimal_price': optimal_price,
        'price_change_pct': round(((optimal_price - current_price) / current_price) * 100, 1),
        'predicted_demand': optimal_demand,
        'expected_revenue': max_revenue,
        'fixed_revenue': fixed_revenue,
        'revenue_improvement_pct': improvement,
        'elasticity': get_elasticity(current_price),
        'price_curve': [round(float(p), 2) for p in price_points],
        'revenue_curve': revenues,
        'demand_curve': demands,
    }


def optimize_product(product_row, demand_data):
    """
    Run price optimization for a single product.
    
    Args:
        product_row  : pandas Series with product_id, price, etc.
        demand_data  : DataFrame with demand history
    
    Returns:
        Optimization results dictionary
    """
    pid = product_row['product_id']
    current_price = product_row['price']
    
    # Get average demand for this product
    prod_demand = demand_data[demand_data['product_id'] == pid]
    if len(prod_demand) == 0:
        return None
    
    avg_demand = prod_demand['units_sold'].mean()
    
    return find_optimal_price(current_price, avg_demand)


# ─────────────────────────────────────────────────────────────
# DEMO: Run optimization on sample products
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("  PRICE OPTIMIZATION MODEL - DEMO")
    print("=" * 65)
    
    # Example products at different price tiers
    examples = [
        {'name': 'USB Cable',              'price': 199,    'demand': 250},
        {'name': 'boAt Earbuds',           'price': 1499,   'demand': 180},
        {'name': 'Fire-Boltt Smartwatch',  'price': 3999,   'demand': 120},
        {'name': 'Samsung 43" LED TV',     'price': 30990,  'demand': 137},
        {'name': 'Sony 65" 4K TV',         'price': 77990,  'demand': 158},
    ]
    
    print(f"\n  {'Product':<25} {'Current':>10} {'Optimal':>10} {'Change':>8} {'Rev Gain':>10}")
    print("  " + "-" * 65)
    
    for ex in examples:
        result = find_optimal_price(ex['price'], ex['demand'])
        print(f"  {ex['name']:<25} "
              f"₹{ex['price']:>8,} "
              f"₹{result['optimal_price']:>8,} "
              f"{result['price_change_pct']:>+6.1f}% "
              f"{result['revenue_improvement_pct']:>+8.1f}%")
    
    print(f"\n  Elasticity values used:")
    for tier, info in ELASTICITY_TABLE.items():
        print(f"    {tier:<12} : {info['elasticity']} (up to ₹{info['max_price']:,})")
    
    print()
