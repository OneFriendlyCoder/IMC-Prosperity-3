import numpy as np
import itertools
import math
import heapq

# Define the grid data from the image
arr = np.array([[(80, 6), (50, 4), (83, 7), (31, 2), (60, 4)],
                [(89, 8), (10, 1), (37, 3), (70, 4), (90, 10)],
                [(17, 1), (40, 3), (73, 4), (100, 15), (20, 2)],
                [(41, 3), (79, 5), (23, 2), (47, 3), (30, 2)]])

# Update constants for the new problem
BASE_TREASURE = 10000  # Changed from 7500
SECOND_FEE = 50000     # Changed from 25000

def fee(n):
    """Compute the fee for expeditions.
    
    Parameters
    ----------
    n : int
        Number of expeditions (1 or 2 only).
    
    Returns
    -------
    float
        Fee.
    """
    if n == 1:
        return 0
    if n == 2:
        return -SECOND_FEE
    raise ValueError("Only 1 or 2 expeditions allowed")

def calculate_probabilities_from_thresholds():
    """Calculate the probability distribution of players based on threshold information.
    
    Assumes rational players who prefer destinations with higher thresholds.
    
    Returns
    -------
    ndarray
        Probability distribution across all destinations (flattened).
    """
    # Get the thresholds
    thresholds = compute_profitability_threshold()
    
    # Flatten to work with all destinations
    flat_thresholds = thresholds.flatten()
    
    # Print the shape of the flattened thresholds for debugging
    print("Shape of flat_thresholds:", flat_thresholds.shape)
    
    # Remove negative thresholds (unprofitable for second expedition)
    valid_thresholds = np.maximum(flat_thresholds, 0)
    
    # Use threshold values as weights for probability distribution
    # Higher threshold means more attractive destination
    if np.sum(valid_thresholds) > 0:
        probabilities = valid_thresholds / np.sum(valid_thresholds)
    else:
        # If all thresholds are non-positive, use equal distribution
        probabilities = np.ones_like(flat_thresholds) / len(flat_thresholds)
    
    # Return flattened probabilities
    return probabilities


def compute_profitability_threshold():

    """Compute threshold for when second expedition becomes profitable."""

    second_threshold = np.zeros((4, 5))  # Ensure correct shape

    

    for i in range(arr.shape[0]):

        for j in range(arr.shape[1]):

            mult, hunt = arr[i, j]

            # Calculate threshold for each cell

            second_threshold[i, j] = (mult / 5 - hunt) / 100

    

    print("Calculated thresholds:")

    print(second_threshold)  # Print the calculated thresholds

    return second_threshold

def maximin2():
    """Solves the maximin optimization problem for two expeditions."""
    max_val = float('-inf')
    best_pair = None
    
    for (mult1, hunt1), (mult2, hunt2) in itertools.combinations(arr.reshape((-1, 2)), 2):
        # Worst case: all players go to our destinations (50% each)
        val1 = mult1 / (hunt1 + 50) * BASE_TREASURE
        val2 = mult2 / (hunt2 + 50) * BASE_TREASURE
        total_val = val1 + val2 + fee(2)
        
        if total_val > max_val:
            max_val = total_val
            best_pair = ((mult1, hunt1), (mult2, hunt2))
    
    return best_pair[0], best_pair[1], max_val

def optimize_two_expeditions_with_probabilities():
    """Find the most profitable pair of expeditions with probability-based player distribution.
    
    Returns
    -------
    list
        List of tuples containing (first expedition, second expedition, expected profit).
    """
    # Calculate the probability distribution (flattened)
    probabilities = calculate_probabilities_from_thresholds()
    
    results = []  # List to store all combinations and their profits
    
    # Convert array to list of (mult, hunt) tuples
    all_spots = list(arr.reshape(-1, 2))
    
    # Try all combinations of two spots
    for i, ((mult1, hunt1), p1) in enumerate(zip(all_spots, probabilities)):
        for j, ((mult2, hunt2), p2) in enumerate(zip(all_spots, probabilities)):
            if i >= j:  # Avoid duplicates and same spot twice
                continue
            
            # Calculate expected profit based on probability distribution
            exp_players1 = float(p1) * 100
            exp_players2 = float(p2) * 100
            
            # Extract multiplier and hunt values as floats
            m1 = float(mult1)
            h1 = float(hunt1)
            m2 = float(mult2)
            h2 = float(hunt2)
            
            val1 = m1 / (h1 + exp_players1) * BASE_TREASURE
            val2 = m2 / (h2 + exp_players2) * BASE_TREASURE
            total_val = val1 + val2 + fee(2)
            
            # Store the result
            results.append(((mult1, hunt1), (mult2, hunt2), total_val))
    
    # Sort results by total_val in descending order and get the top 10
    top_results = sorted(results, key=lambda x: x[2], reverse=True)[:10]
    
    return top_results

def main():
    # Calculate probabilities based on thresholds (flattened)
    probabilities = calculate_probabilities_from_thresholds()
    print("Probability distribution based on thresholds (flat):")
    with np.printoptions(precision=3, suppress=True):
        print(probabilities)
    
    # For better visualization, reshape the probabilities to match the grid
    prob_grid = probabilities.reshape(arr.shape[0], arr.shape[1])
    print("\nProbability distribution reshaped to grid:")
    with np.printoptions(precision=3, suppress=True):
        print(prob_grid)
    
    # Optimize two expeditions using these probabilities and get the top strategies
    top_strategies = optimize_two_expeditions_with_probabilities()
    
    print(f"\nTop 10 2-expedition strategies:")
    for idx, (exp1, exp2, profit) in enumerate(top_strategies):
        print(f"Strategy {idx + 1}:")
        print(f"  First expedition: {exp1}")
        print(f"  Second expedition: {exp2}")
        print(f"  Expected profit: {profit:.2f}")
    
    # For comparison, show the maximin solution
    max_exp1, max_exp2, max_profit = maximin2()
    print(f"\nFor comparison, maximin solution:")
    print(f"First expedition: {max_exp1}")
    print(f"Second expedition: {max_exp2}")
    print(f"Guaranteed minimum profit: {max_profit:.2f}")
    
    # Analyze whether two expeditions are more profitable than one
    best_single = (-1, -1)
    best_single_profit = -float('inf')
    
    # Use the flattened array directly
    all_spots = list(arr.reshape(-1, 2))
    
    for (mult, hunt), prob in zip(all_spots, probabilities):
        mult_val = float(mult)
        hunt_val = float(hunt)
        p = float(prob)
        
        expected_players = p * 100
        profit = mult_val / (hunt_val + expected_players) * BASE_TREASURE
        
        if profit > best_single_profit:
            best_single_profit = profit
            best_single = (mult, hunt)
    
    print(f"\nBest single expedition: {best_single}")
    print(f"Expected profit from single expedition: {best_single_profit:.2f}")
    print(f"Sending two expeditions is {'more' if best_single_profit < max_profit else 'less'} profitable than one.")

if __name__ == "__main__":
    main()