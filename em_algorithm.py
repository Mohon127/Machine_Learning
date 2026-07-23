import numpy as np

def em_coin_flip_flexible(sequences, theta_A_init, theta_B_init, threshold=1e-6, max_iter=500):
    """
    Flexible EM Algorithm for any number of coin flip sequences.
    
    Parameters:
    - sequences: List of tuples/lists, where each element is (Heads, Tails) or [Heads, Tails]
    - theta_A_init: Initial probability of heads for Coin A
    - theta_B_init: Initial probability of heads for Coin B
    - threshold: Convergence criteria delta limit
    - max_iter: Hard cutoff for total iterations
    """
    theta_A = theta_A_init
    theta_B = theta_B_init
    num_sequences = len(sequences)
    
    print(f"Loaded dataset with {num_sequences} sequences.")
    print(f"Iteration 0: Initial Guess -> Theta_A = {theta_A:.3f}, Theta_B = {theta_B:.3f}\n")
    
    for i in range(1, max_iter + 1):
        total_A_heads = 0.0
        total_A_tails = 0.0
        total_B_heads = 0.0
        total_B_tails = 0.0
        
        # Format dynamic headers
        print(f"--- Iteration {i} (Using Theta_A = {theta_A:.5f}, Theta_B = {theta_B:.5f}) ---")
        headers = [
            "Seq", "Head", "Tails", "Likelihood A", "Likelihood B", 
            "Prob(Coin A)", "Prob(Coin B)", "Attr to A (H, T)", "Attr to B (H, T)"
        ]
        print(f"{headers[0]:<5} | {headers[1]:<4} | {headers[2]:<5} | {headers[3]:<12} | {headers[4]:<12} | {headers[5]:<12} | {headers[6]:<12} | {headers[7]:<16} | {headers[8]:<16}")
        print("-" * 122)
        
        for idx, sequence in enumerate(sequences):
            H, T = sequence[0], sequence[1]
            
            # 1. E-Step: Calculate Likelihoods (using clip to prevent absolute 0/1 calculation errors)
            t_A = np.clip(theta_A, 1e-12, 1.0 - 1e-12)
            t_B = np.clip(theta_B, 1e-12, 1.0 - 1e-12)
            
            lik_A = (t_A ** H) * ((1.0 - t_A) ** T)
            lik_B = (t_B ** H) * ((1.0 - t_B) ** T)
            
            # Handle edge case where both likelihoods are mathematically zero
            total_lik = lik_A + lik_B
            if total_lik == 0:
                prob_A = 0.5
                prob_B = 0.5
            else:
                prob_A = lik_A / total_lik
                prob_B = 1.0 - prob_A
            
            # Distribute observed heads and tails proportionally
            attr_A_H = prob_A * H
            attr_A_T = prob_A * T
            attr_B_H = prob_B * H
            attr_B_T = prob_B * T
            
            # Accumulate totals for the M-step
            total_A_heads += attr_A_H
            total_A_tails += attr_A_T
            total_B_heads += attr_B_H
            total_B_tails += attr_B_T
            
            print(f"{idx+1:<5} | {H:<4} | {T:<5} | {lik_A:<12.6e} | {lik_B:<12.6e} | {prob_A:<12.3f} | {prob_B:<12.3f} | ({attr_A_H:.2f}, {attr_A_T:.2f})   | ({attr_B_H:.2f}, {attr_B_T:.2f})")
        
        print("-" * 122)
        print(f"{'Sum':<18} | {'':<12} | {'':<12} | {'':<12} | {'':<12} | ({total_A_heads:.2f}, {total_A_tails:.2f})   | ({total_B_heads:.2f}, {total_B_tails:.2f})")
        
        # 2. M-Step: Compute new theta parameters
        denom_A = total_A_heads + total_A_tails
        denom_B = total_B_heads + total_B_tails
        
        # Safety fallback if a coin gets assigned 0 weight across the entire dataset
        new_theta_A = total_A_heads / denom_A if denom_A > 0 else theta_A
        new_theta_B = total_B_heads / denom_B if denom_B > 0 else theta_B
        
        print(f"M-Step Update -> New Theta_A = {new_theta_A:.5f}, New Theta_B = {new_theta_B:.5f}")
        
        # 3. Convergence Check
        diff_A = abs(new_theta_A - theta_A)
        diff_B = abs(new_theta_B - theta_B)
        
        if diff_A < threshold and diff_B < threshold:
            print(f"\n>> CONVERGED! Process stopped successfully at Iteration {i} (ΔA={diff_A:.2e}, ΔB={diff_B:.2e}) <<")
            return new_theta_A, new_theta_B
            
        theta_A = new_theta_A
        theta_B = new_theta_B
        print()

    print("\n>> Process completed up to maximum iterations without meeting strict threshold limit. <<")
    return theta_A, theta_B

# --- Test with an Arbitrary Array of Sequences ---
# You can change this to any number of sequences with any distribution of flips!
arbitrary_sequences = [
    (8, 7),   # 10 flips
    (6, 9),   # 10 flips
    (4, 11),  # 20 flips 
    (10, 5),   # 10 flips
    # (12, 3),   # 10 flips
]

initial_theta_A = 0.80
initial_theta_B = 0.30

# Run simulation
final_A, final_B = em_coin_flip_flexible(
    arbitrary_sequences, 
    initial_theta_A, 
    initial_theta_B, 
    threshold=1e-3
)


# 
# import numpy as np

# def em_coin_flip_converge(sequences, theta_A_init, theta_B_init, threshold=1e-6, max_iter=20):
#     theta_A = theta_A_init
#     theta_B = theta_B_init
    
#     print(f"Iteration 0: Initial Guess -> Theta_A = {theta_A:.3f}, Theta_B = {theta_B:.3f}\n")
    
#     for i in range(1, max_iter + 1):
#         total_A_heads = 0
#         total_A_tails = 0
#         total_B_heads = 0
#         total_B_tails = 0
        
#         # Table Headers (8 main columns as requested)
#         print(f"--- Iteration {i} (Using Theta_A = {theta_A:.5f}, Theta_B = {theta_B:.5f}) ---")
#         headers = [
#             "Seq", "Head", "Tails", "Likelihood A", "Likelihood B", 
#             "Prob(Coin A)", "Prob(Coin B)", "Attr to A (H, T)", "Attr to B (H, T)"
#         ]
#         print(f"{headers[0]:<4} | {headers[1]:<4} | {headers[2]:<5} | {headers[3]:<12} | {headers[4]:<12} | {headers[5]:<12} | {headers[6]:<12} | {headers[7]:<16} | {headers[8]:<16}")
#         print("-" * 120)
        
#         for idx, (H, T) in enumerate(sequences):
#             # 1. E-Step: Calculate Likelihoods
#             lik_A = (theta_A ** H) * ((1 - theta_A) ** T)
#             lik_B = (theta_B ** H) * ((1 - theta_B) ** T)
            
#             # Posterior probabilities for both coins
#             prob_A = lik_A / (lik_A + lik_B)
#             prob_B = 1.0 - prob_A
            
#             # Distribute observed heads and tails proportionally
#             attr_A_H = prob_A * H
#             attr_A_T = prob_A * T
#             attr_B_H = prob_B * H
#             attr_B_T = prob_B * T
            
#             # Accumulate totals for the M-step
#             total_A_heads += attr_A_H
#             total_A_tails += attr_A_T
#             total_B_heads += attr_B_H
#             total_B_tails += attr_B_T
            
#             print(f"{idx+1:<4} | {H:<4} | {T:<5} | {lik_A:<12.6f} | {lik_B:<12.6f} | {prob_A:<12.3f} | {prob_B:<12.3f} | ({attr_A_H:.2f}, {attr_A_T:.2f})   | ({attr_B_H:.2f}, {attr_B_T:.2f})")
        
#         print("-" * 120)
#         print(f"{'Sum':<17} | {'':<12} | {'':<12} | {'':<12} | {'':<12} | ({total_A_heads:.2f}, {total_A_tails:.2f})   | ({total_B_heads:.2f}, {total_B_tails:.2f})")
        
#         # 2. M-Step: Compute new theta parameters
#         new_theta_A = total_A_heads / (total_A_heads + total_A_tails)
#         new_theta_B = total_B_heads / (total_B_heads + total_B_tails)
        
#         print(f"M-Step Update -> New Theta_A = {new_theta_A:.5f}, New Theta_B = {new_theta_B:.5f}")
        
#         # 3. Convergence Check
#         diff_A = abs(new_theta_A - theta_A)
#         diff_B = abs(new_theta_B - theta_B)
        
#         if diff_A < threshold and diff_B < threshold:
#             print(f"\n>> CONVERGED! Stop criteria met at Iteration {i} (Changes: ΔA={diff_A:.2e}, ΔB={diff_B:.2e}) <<")
#             break
            
#         # Update parameters for the next iteration
#         theta_A = new_theta_A
#         theta_B = new_theta_B
#         print()

# # --- Run the simulation ---
# observed_data = [
#     (12, 3),  # Sequence 1
#     (5, 10),  # Sequence 3
#     (11, 4),  # Sequence 2
#     (6, 9)   # Sequence 4
# ]

# initial_theta_A = 0.80
# initial_theta_B = 0.30
# convergence_threshold = 1e-8  # Stops when parameters change by less than 0.000001

# em_coin_flip_converge(observed_data, initial_theta_A, initial_theta_B, threshold=convergence_threshold)




# import numpy as np

# def em_coin_flip(sequences, theta_A_init, theta_B_init, max_iter=10):
#     # Current estimates for the parameters
#     theta_A = theta_A_init
#     theta_B = theta_B_init
    
#     print(f"Iteration 0: Initial Guess -> Theta_A = {theta_A:.3f}, Theta_B = {theta_B:.3f}\n")
    
#     for i in range(1, max_iter + 1):
#         total_A_heads = 0
#         total_A_tails = 0
#         total_B_heads = 0
#         total_B_tails = 0
        
#         print(f"--- Iteration {i} (Using Theta_A = {theta_A:.3f}, Theta_B = {theta_B:.3f}) ---")
#         print(f"{'Seq':<4} | {'H':<2} | {'T':<2} | {'Likelihood A':<12} | {'Likelihood B':<12} | {'Prob(Coin A)':<12} | {'Attr to A (H, T)':<16} | {'Attr to B (H, T)':<16}")
#         print("-" * 105)
        
#         for idx, (H, T) in enumerate(sequences):
#             # 1. E-Step: Calculate Likelihoods
#             lik_A = (theta_A ** H) * ((1 - theta_A) ** T)
#             lik_B = (theta_B ** H) * ((1 - theta_B) ** T)
            
#             # Calculate posterior probability for Coin A (assuming equal 0.5 prior)
#             prob_A = lik_A / (lik_A + lik_B)
#             prob_B = 1 - prob_A
            
#             # Distribute the observed heads and tails proportionally
#             attr_A_H = prob_A * H
#             attr_A_T = prob_A * T
#             attr_B_H = prob_B * H
#             attr_B_T = prob_B * T
            
#             # Accumulate totals for the M-step
#             total_A_heads += attr_A_H
#             total_A_tails += attr_A_T
#             total_B_heads += attr_B_H
#             total_B_tails += attr_B_T
            
#             print(f"{idx+1:<4} | {H:<2} | {T:<2} | {lik_A:<12.6f} | {lik_B:<12.6f} | {prob_A:<12.3f} | ({attr_A_H:.2f}, {attr_A_T:.2f})   | ({attr_B_H:.2f}, {attr_B_T:.2f})")
        
#         print("-" * 105)
#         print(f"{'Sum':<13} {'':<28} | {'':<12} | ({total_A_heads:.2f}, {total_A_tails:.2f})   | ({total_B_heads:.2f}, {total_B_tails:.2f})")
        
#         # 2. M-Step: Update theta estimates based on accumulated fractional counts
#         theta_A = total_A_heads / (total_A_heads + total_A_tails)
#         theta_B = total_B_heads / (total_B_heads + total_B_tails)
        
#         print(f"M-Step Update -> New Theta_A = {theta_A:.3f}, New Theta_B = {theta_B:.3f}\n")

# # --- Run the Simulation ---
# # Define our 4 sequences: (Heads, Tails)
# observed_data = [
#     (5, 5),  # Sequence 1
#     (9, 1),  # Sequence 2
#     (8, 2),  # Sequence 3
#     (4, 6)   # Sequence 4
# ]

# # Set the identical starting parameters from the math example
# initial_theta_A = 0.60
# initial_theta_B = 0.50

# # Run for 10 iterations
# em_coin_flip(observed_data, initial_theta_A, initial_theta_B, max_iter=10)