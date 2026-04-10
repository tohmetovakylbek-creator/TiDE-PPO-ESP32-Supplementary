"""
Reward Coefficient Sensitivity Analysis: β × λ Sweep
=====================================================

Addresses Reviewer #1 Comment 1 and Reviewer #3 Comment 1:
  "Specification of peak penalty coefficient beta relies on empirical 
   tuning, lacking systematic sensitivity analysis"

Trains TiDE-PPO agents across a grid of (β, λ) values and evaluates
reward, SoC violations, and peak load for each combination.

Usage:
    # Full sweep (~5 hours on GPU):
    python run_sensitivity_beta_lambda.py

    # Quick test (~30 min):
    python run_sensitivity_beta_lambda.py --quick

Output:
    sensitivity_beta_lambda.json — full results
    Console: formatted table for manuscript

Requires: env_tide_wrapper.py, tide_model_final.pth, schema_with_ev.json
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# ─── Paths ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMA = os.path.join(BASE_DIR, 'schema_with_ev.json')
EV_DATA = os.path.join(BASE_DIR, 'custom_data', 'ev_profile_1.csv')
TIDE_MODEL = os.path.join(BASE_DIR, 'tide_model_final.pth')

# ─── Import environment ───
from env_tide_wrapper import TiDEAugmentedEnv

# ─── Sweep Configuration ───
BETA_VALUES = [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]
LAMBDA_VALUES = [1.0, 10.0, 50.0, 100.0, 200.0]

# Quick test mode
BETA_QUICK = [3.0, 6.0, 12.0]
LAMBDA_QUICK = [10.0, 100.0]

SEEDS = [42, 123]              # 2 seeds sufficient for sensitivity trends
TIMESTEPS = 150_000            # Balanced: enough for convergence, manageable time
TIMESTEPS_QUICK = 50_000

VARIANT = 'A'                  # TiDE latent (94-dim)


class RewardOverrideEnv(TiDEAugmentedEnv):
    """
    Wraps TiDEAugmentedEnv to override β and λ in the reward calculation.
    
    The base environment may compute reward internally using CityLearn's 
    default. This wrapper intercepts the reward and recomputes it using
    the specified β and λ values.
    """
    
    def __init__(self, schema_path, ev_data_path, tide_model_path, 
                 variant='A', beta=6.0, lam=100.0):
        super().__init__(schema_path, ev_data_path, tide_model_path, variant=variant)
        self.beta = beta
        self.lam = lam
        self._step_count = 0
    
    def step(self, action):
        obs, base_reward, done, info = super().step(action)
        
        # ─── Recompute reward with custom β, λ ───
        # Get grid power and SoC from the environment
        b = self.env.buildings[0]
        t_idx = self.env.time_step - 1 if self.env.time_step > 0 else 0
        
        # Net electricity consumption = P_grid
        p_grid = b.net_electricity_consumption[t_idx] if t_idx < len(b.net_electricity_consumption) else 0.0
        
        # Current price (approximate from base reward or use ToU schedule)
        hour = self.env.time_step % 24
        if 0 <= hour < 7 or 22 <= hour < 24:
            price = 0.05   # Off-peak
        elif 16 <= hour < 20:
            price = 0.35   # Peak
        else:
            price = 0.15   # Standard
        
        # EV SoC
        ev_soc = b.custom_ev._soc[0]
        
        # ─── Reward components (Eq. 2-5) ───
        c_energy = price * max(0.0, p_grid)           # Eq. 2
        c_peak = self.beta * (p_grid ** 2)            # Eq. 3
        c_safety = self.lam if (ev_soc < 0.1 or ev_soc > 0.95) else 0.0  # Eq. 4
        
        reward = -(c_energy + c_peak + c_safety)      # Eq. 5
        
        # Track violations
        soc_violation = (ev_soc < 0.1) or (ev_soc > 0.95)
        
        # Add info for analysis
        info['custom_reward'] = reward
        info['c_energy'] = c_energy
        info['c_peak'] = c_peak
        info['c_safety'] = c_safety
        info['soc_violation'] = soc_violation
        info['ev_soc'] = ev_soc
        info['p_grid'] = p_grid
        
        self._step_count += 1
        
        return obs, reward, done, info


def train_and_evaluate(beta, lam, seed, timesteps):
    """Train one PPO agent with given β, λ and evaluate."""
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    def make_env():
        return RewardOverrideEnv(
            SCHEMA, EV_DATA, TIDE_MODEL,
            variant=VARIANT, beta=beta, lam=lam
        )
    
    env = DummyVecEnv([make_env])
    
    model = PPO(
        "MlpPolicy", env, verbose=0,
        learning_rate=3e-4, n_steps=2048, batch_size=64,
        n_epochs=10, gamma=0.99, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01, seed=seed,
    )
    
    t0 = time.time()
    model.learn(total_timesteps=timesteps)
    train_time = time.time() - t0
    
    # ─── Evaluate ───
    eval_env = RewardOverrideEnv(
        SCHEMA, EV_DATA, TIDE_MODEL,
        variant=VARIANT, beta=beta, lam=lam
    )
    
    total_reward = 0.0
    total_violations = 0
    peak_loads = []
    total_steps = 0
    c_energy_sum = 0.0
    c_peak_sum = 0.0
    c_safety_sum = 0.0
    
    NUM_EVAL_EPISODES = 3
    for ep in range(NUM_EVAL_EPISODES):
        obs = eval_env.reset()
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            
            total_reward += reward
            total_steps += 1
            
            if info.get('soc_violation', False):
                total_violations += 1
            
            p_grid = info.get('p_grid', 0.0)
            peak_loads.append(abs(p_grid))
            
            c_energy_sum += info.get('c_energy', 0.0)
            c_peak_sum += info.get('c_peak', 0.0)
            c_safety_sum += info.get('c_safety', 0.0)
    
    env.close()
    
    return {
        'beta': beta,
        'lambda': lam,
        'seed': seed,
        'reward': float(total_reward / NUM_EVAL_EPISODES),
        'violations': total_violations,
        'violation_rate': float(total_violations / max(total_steps, 1)),
        'peak_load': float(np.max(peak_loads)) if peak_loads else 0.0,
        'mean_peak': float(np.mean(peak_loads)) if peak_loads else 0.0,
        'avg_c_energy': float(c_energy_sum / max(total_steps, 1)),
        'avg_c_peak': float(c_peak_sum / max(total_steps, 1)),
        'avg_c_safety': float(c_safety_sum / max(total_steps, 1)),
        'train_time': train_time,
    }


def format_table(results):
    """Print formatted sensitivity table for manuscript."""
    
    # Group by (beta, lambda)
    grid = {}
    for r in results:
        key = (r['beta'], r['lambda'])
        if key not in grid:
            grid[key] = []
        grid[key].append(r)
    
    # ─── Table 1: Reward ───
    print("\n" + "=" * 90)
    print("SENSITIVITY TABLE: Mean Cumulative Reward (3 seeds)")
    print("=" * 90)
    
    # Header
    bl = 'β \\ λ'
    header = f"{bl:>10}"
    for lam in sorted(set(r['lambda'] for r in results)):
        header += f" | {lam:>10.0f}"
    print(header)
    print("-" * len(header))
    
    for beta in sorted(set(r['beta'] for r in results)):
        row = f"{beta:>10.1f}"
        for lam in sorted(set(r['lambda'] for r in results)):
            key = (beta, lam)
            if key in grid:
                mean_r = np.mean([r['reward'] for r in grid[key]])
                row += f" | {mean_r:>10.1f}"
            else:
                row += f" | {'—':>10}"
        print(row)
    
    # ─── Table 2: Violations ───
    print("\n" + "=" * 90)
    print("SENSITIVITY TABLE: Total SoC Violations (3 seeds)")
    print("=" * 90)

    bl = 'β \\ λ'
    header = f"{bl:>10}"
    for lam in sorted(set(r['lambda'] for r in results)):
        header += f" | {lam:>10.0f}"
    print(header)
    print("-" * len(header))
    
    for beta in sorted(set(r['beta'] for r in results)):
        row = f"{beta:>10.1f}"
        for lam in sorted(set(r['lambda'] for r in results)):
            key = (beta, lam)
            if key in grid:
                total_v = sum(r['violations'] for r in grid[key])
                row += f" | {total_v:>10d}"
            else:
                row += f" | {'—':>10}"
        print(row)
    
    # ─── Table 3: Peak Load ───
    print("\n" + "=" * 90)
    print("SENSITIVITY TABLE: Mean Peak Load kW (3 seeds)")
    print("=" * 90)

    bl = 'β \\ λ'
    header = f"{bl:>10}"
    for lam in sorted(set(r['lambda'] for r in results)):
        header += f" | {lam:>10.0f}"
    print(header)
    print("-" * len(header))
    
    for beta in sorted(set(r['beta'] for r in results)):
        row = f"{beta:>10.1f}"
        for lam in sorted(set(r['lambda'] for r in results)):
            key = (beta, lam)
            if key in grid:
                mean_p = np.mean([r['peak_load'] for r in grid[key]])
                row += f" | {mean_p:>10.2f}"
            else:
                row += f" | {'—':>10}"
        print(row)
    
    # ─── Identify optimal ───
    print("\n" + "=" * 90)
    print("OPTIMAL CONFIGURATIONS")
    print("=" * 90)
    
    # Best reward with zero violations
    safe_configs = [(k, v) for k, v in grid.items() 
                    if sum(r['violations'] for r in v) == 0]
    
    if safe_configs:
        best = max(safe_configs, key=lambda x: np.mean([r['reward'] for r in x[1]]))
        print(f"  Best reward (0 violations): β={best[0][0]}, λ={best[0][1]}")
        print(f"    Reward: {np.mean([r['reward'] for r in best[1]]):.1f}")
        print(f"    Peak: {np.mean([r['peak_load'] for r in best[1]]):.2f} kW")
    else:
        print("  No zero-violation configurations found!")
    
    # Overall best reward (may have violations)
    overall_best = max(grid.items(), key=lambda x: np.mean([r['reward'] for r in x[1]]))
    print(f"\n  Best reward (any violations): β={overall_best[0][0]}, λ={overall_best[0][1]}")
    print(f"    Reward: {np.mean([r['reward'] for r in overall_best[1]]):.1f}")
    viol = sum(r['violations'] for r in overall_best[1])
    print(f"    Violations: {viol}")


def main():
    parser = argparse.ArgumentParser(description="β × λ Sensitivity Analysis")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = [42, 123, 256]
    timesteps = 150_000

    # Two 1D sweeps instead of full grid
    sweep_configs = []

    # Sweep 1: vary β, fix λ=100
    for beta in [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]:
        for seed in seeds:
            sweep_configs.append((beta, 100.0, seed))

    # Sweep 2: vary λ, fix β=6.0 (skip β=6,λ=100 — already in sweep 1)
    for lam in [1.0, 10.0, 50.0, 200.0]:
        for seed in seeds:
            sweep_configs.append((6.0, lam, seed))

    total_runs = len(sweep_configs)
    print(f"{'='*70}")
    print(f"β × λ SENSITIVITY ANALYSIS (1D sweeps)")
    print(f"  Sweep 1: β ∈ {{1,3,6,9,12,15}}, λ=100 (18 runs)")
    print(f"  Sweep 2: λ ∈ {{1,10,50,200}}, β=6.0 (12 runs)")
    print(f"  Seeds: {seeds}, Timesteps: {timesteps:,}")
    print(f"  Total runs: {total_runs}")
    est = total_runs * timesteps / 600_000
    print(f"  Estimated time: ~{est:.0f} hours")
    print(f"{'='*70}\n")

    for f in [SCHEMA, EV_DATA, TIDE_MODEL]:
        if not os.path.exists(f):
            print(f"NOT FOUND: {f}")
            sys.exit(1)

    all_results = []
    for i, (beta, lam, seed) in enumerate(sweep_configs):
        print(f"  [{i+1}/{total_runs}] β={beta}, λ={lam}, seed={seed} ...",
              end="", flush=True)
        result = train_and_evaluate(beta, lam, seed, timesteps)
        all_results.append(result)
        print(f" reward={result['reward']:.1f}, "
              f"viol={result['violations']}, "
              f"peak={result['peak_load']:.2f} kW, "
              f"time={result['train_time']:.0f}s")

    # Print sweep tables
    print(f"\n{'='*70}")
    print("SWEEP 1: β variation (λ=100 fixed)")
    print(f"{'='*70}")
    print(f"{'β':>6} | {'Reward (Mean±Std)':>20} | {'Violations':>10} | {'Peak kW':>10}")
    print("-" * 55)
    for beta in [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]:
        runs = [r for r in all_results if r['beta']==beta and r['lambda']==100.0]
        rewards = [r['reward'] for r in runs]
        viols = sum(r['violations'] for r in runs)
        peaks = [r['peak_load'] for r in runs]
        print(f"{beta:>6.1f} | {np.mean(rewards):>9.1f} ± {np.std(rewards):>7.1f} | "
              f"{viols:>10d} | {np.mean(peaks):>10.2f}")

    print(f"\n{'='*70}")
    print("SWEEP 2: λ variation (β=6.0 fixed)")
    print(f"{'='*70}")
    print(f"{'λ':>6} | {'Reward (Mean±Std)':>20} | {'Violations':>10} | {'Peak kW':>10}")
    print("-" * 55)
    for lam in [1.0, 10.0, 50.0, 100.0, 200.0]:
        runs = [r for r in all_results if r['lambda']==lam and r['beta']==6.0]
        rewards = [r['reward'] for r in runs]
        viols = sum(r['violations'] for r in runs)
        peaks = [r['peak_load'] for r in runs]
        print(f"{lam:>6.0f} | {np.mean(rewards):>9.1f} ± {np.std(rewards):>7.1f} | "
              f"{viols:>10d} | {np.mean(peaks):>10.2f}")

    output = {
        'config': {
            'sweep_type': '1D sweeps (beta at lambda=100, lambda at beta=6)',
            'seeds': seeds, 'timesteps': timesteps, 'variant': VARIANT,
        },
        'results': all_results,
    }
    save_path = os.path.join(BASE_DIR, 'sensitivity_beta_lambda.json')
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✅ Saved to {save_path}")
    if __name__ == "__main__":
        main()