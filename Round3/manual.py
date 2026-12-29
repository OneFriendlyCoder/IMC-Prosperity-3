import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# Constants
SALE_PRICE = 320
LOW_BAND = (160, 200)
HIGH_BAND = (250, 320)
TOTAL_RANGE = (LOW_BAND[1] - LOW_BAND[0]) + (HIGH_BAND[1] - HIGH_BAND[0])

# Simulate reserve prices for many turtles
def simulate_reserves(n_turtles):
    n_low = int(n_turtles * (LOW_BAND[1] - LOW_BAND[0]) / TOTAL_RANGE)
    n_high = n_turtles - n_low
    reserves_low = np.random.uniform(LOW_BAND[0], LOW_BAND[1], n_low)
    reserves_high = np.random.uniform(HIGH_BAND[0], HIGH_BAND[1], n_high)
    reserves = np.concatenate([reserves_low, reserves_high])
    np.random.shuffle(reserves)
    return reserves

# Probability of winning given a bid (proportion of reserves below bid)
def prob_win(bid):
    p_low = max(0, min(bid, LOW_BAND[1]) - LOW_BAND[0])
    p_high = max(0, min(bid, HIGH_BAND[1]) - HIGH_BAND[0])
    return (p_low + p_high) / TOTAL_RANGE

# Penalty factor function
def penalty_factor(your_bid, avg_bid):
    if your_bid >= avg_bid:
        return 1.0
    else:
        numerator = SALE_PRICE - avg_bid
        denominator = SALE_PRICE - your_bid
        if denominator <= 0:
            return 0.0
        return (numerator / denominator) ** 3

# Expected profit function to maximize (negative for minimizer)
def expected_profit(bids, avg_bid_samples):
    b1, b2 = bids
    if b2 <= b1:  # Ensure second bid is higher than first
        return np.inf  # Penalize invalid bids
    
    # Probability of winning on first bid
    p1 = prob_win(b1)
    profit_first = p1 * (SALE_PRICE - b1)
    
    # Probability of winning on second bid (only if first bid fails)
    p2 = prob_win(b2) - prob_win(b1)  # Only reserves between b1 and b2
    
    # Compute penalty factors for sampled average bids
    penalties = np.array([penalty_factor(b2, avg) for avg in avg_bid_samples])
    expected_penalty = np.mean(penalties)
    
    profit_second = p2 * (SALE_PRICE - b2) * expected_penalty
    
    total_profit = profit_first + profit_second
    return -total_profit  # negative for minimization

# Generate plausible average second bids using Beta distribution
def simulate_avg_second_bids(n_traders=6000, n_simulations=5000):
    # Beta distribution skewed towards higher bids (alpha > beta)
    alpha, beta = 15, 12
    bids = HIGH_BAND[0] + (HIGH_BAND[1] - HIGH_BAND[0]) * np.random.beta(alpha, beta, (n_simulations, n_traders))
    avg_bids = np.mean(bids, axis=1)
    return avg_bids

def optimize_bids():
    # Generate average second bid samples
    avg_bid_samples = simulate_avg_second_bids()
    
    # Plot distribution of other traders' bids
    plt.figure(figsize=(10, 5))
    plt.hist(avg_bid_samples, bins=50, color='skyblue', edgecolor='black')
    plt.title("Distribution of Other Traders' Average Second Bids")
    plt.xlabel("Average Second Bid")
    plt.ylabel("Frequency")
    plt.show()
    
    # Initial guess: first bid just above low band, second bid in high band
    initial_guess = [201, 280]
    bounds = [(LOW_BAND[0], HIGH_BAND[0]), (HIGH_BAND[0], SALE_PRICE)]  # b1 in low band, b2 in high band
    
    # Constraint: b2 > b1
    constraints = {'type': 'ineq', 'fun': lambda x: x[1] - x[0] - 1}
    
    result = minimize(
        expected_profit,
        initial_guess,
        args=(avg_bid_samples,),
        bounds=bounds,
        constraints=constraints,
        method='SLSQP'
    )
    
    if result.success:
        b1_opt, b2_opt = result.x
        max_profit = -result.fun
        return b1_opt, b2_opt, max_profit
    else:
        raise RuntimeError("Optimization failed")

if __name__ == "__main__":
    low_bid, high_bid, expected_profit_val = optimize_bids()
    print(f"Optimal Low (First) Bid: {low_bid:.2f}")
    print(f"Optimal High (Second) Bid: {high_bid:.2f}")
    print(f"Expected Profit per Turtle: {expected_profit_val:.2f}")
    
    # Additional visualization: Profit landscape
    b1_values = np.linspace(LOW_BAND[0], HIGH_BAND[0], 20)
    b2_values = np.linspace(HIGH_BAND[0], SALE_PRICE, 20)
    B1, B2 = np.meshgrid(b1_values, b2_values)
    Z = np.zeros_like(B1)
    
    avg_bid_samples = simulate_avg_second_bids(n_simulations=1000)
    for i in range(B1.shape[0]):
        for j in range(B1.shape[1]):
            Z[i,j] = -expected_profit([B1[i,j], B2[i,j]], avg_bid_samples)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(B1, B2, Z, levels=20, cmap='viridis')
    plt.colorbar(label='Expected Profit')
    plt.scatter(low_bid, high_bid, c='red', s=100, label='Optimal Bids')
    plt.xlabel('First Bid')
    plt.ylabel('Second Bid')
    plt.title('Expected Profit Landscape')
    plt.legend()
    plt.show()