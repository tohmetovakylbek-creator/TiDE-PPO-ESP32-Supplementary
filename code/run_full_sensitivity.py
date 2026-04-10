"""
Full sensitivity run — patched for CityLearn v2.3.1 + SB3 2.x
Runs 30 configurations: β sweep (λ=100) + λ sweep (β=6)
Seeds: [42, 123, 256], Timesteps: 150,000
"""
import warnings; warnings.filterwarnings('ignore')
import sys, os, time, json, logging
sys.path.insert(0, '/home/user/workspace')
logging.disable(logging.CRITICAL)

import numpy as np
import torch
import gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from env_tide_wrapper_v2 import TiDEAugmentedEnv

BASE_DIR = '/home/user/workspace'
SCHEMA   = os.path.join(BASE_DIR, 'schema_with_ev.json')
EV_DATA  = os.path.join(BASE_DIR, 'custom_data', 'ev_profile_1.csv')
TIDE_MODEL = os.path.join(BASE_DIR, 'tide_model_final.pth')
VARIANT  = 'A'
SEEDS    = [42, 123, 256]
TIMESTEPS = 150_000


class RewardOverrideEnv(TiDEAugmentedEnv):
    def __init__(self, schema_path, ev_data_path, tide_model_path,
                 variant='A', beta=6.0, lam=100.0):
        super().__init__(schema_path, ev_data_path, tide_model_path, variant=variant)
        self.beta = beta
        self.lam  = lam

    def step(self, action):
        aug_obs, _, terminated, truncated, info = super().step(action)

        b     = self.env.buildings[0]
        t_idx = max(0, self.env.time_step - 1)
        p_grid = float(b.net_electricity_consumption[t_idx]) \
                 if t_idx < len(b.net_electricity_consumption) else 0.0

        hour = self.env.time_step % 24
        price = 0.05 if (hour < 7 or hour >= 22) else (0.35 if 16 <= hour < 20 else 0.15)

        ev_soc   = b.custom_ev._soc[0]
        c_energy = price * max(0.0, p_grid)
        c_peak   = self.beta * (p_grid ** 2)
        c_safety = self.lam if (ev_soc < 0.1 or ev_soc > 0.95) else 0.0
        reward   = -(c_energy + c_peak + c_safety)

        info['soc_violation'] = (ev_soc < 0.1) or (ev_soc > 0.95)
        info['p_grid']  = p_grid
        info['c_energy']= c_energy
        info['c_peak']  = c_peak
        info['c_safety']= c_safety
        return aug_obs, reward, terminated, truncated, info


def train_and_evaluate(beta, lam, seed):
    np.random.seed(seed); torch.manual_seed(seed)

    def make_env():
        return RewardOverrideEnv(SCHEMA, EV_DATA, TIDE_MODEL,
                                 variant=VARIANT, beta=beta, lam=lam)

    env   = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", env, verbose=0,
                learning_rate=3e-4, n_steps=2048, batch_size=64,
                n_epochs=10, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01, seed=seed)
    t0 = time.time()
    model.learn(total_timesteps=TIMESTEPS)
    train_time = time.time() - t0

    # Evaluate over 3 episodes
    eval_env   = RewardOverrideEnv(SCHEMA, EV_DATA, TIDE_MODEL,
                                   variant=VARIANT, beta=beta, lam=lam)
    total_reward = 0.0; total_viol = 0; peak_loads = []; steps = 0
    c_energy_sum = c_peak_sum = c_safety_sum = 0.0

    for _ in range(3):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            total_reward += reward; steps += 1
            if info.get('soc_violation', False): total_viol += 1
            peak_loads.append(abs(info.get('p_grid', 0.0)))
            c_energy_sum += info.get('c_energy', 0.0)
            c_peak_sum   += info.get('c_peak',   0.0)
            c_safety_sum += info.get('c_safety',  0.0)

    env.close()
    return {
        'beta': beta, 'lambda': lam, 'seed': seed,
        'reward':         float(total_reward / 3),
        'violations':     total_viol,
        'violation_rate': float(total_viol / max(steps, 1)),
        'peak_load':      float(np.max(peak_loads)) if peak_loads else 0.0,
        'mean_peak':      float(np.mean(peak_loads)) if peak_loads else 0.0,
        'avg_c_energy':   float(c_energy_sum / max(steps, 1)),
        'avg_c_peak':     float(c_peak_sum   / max(steps, 1)),
        'avg_c_safety':   float(c_safety_sum / max(steps, 1)),
        'train_time':     train_time,
    }


def print_sweep_tables(all_results):
    print(f"\n{'='*70}")
    print("SWEEP 1: β variation (λ=100 fixed)")
    print(f"{'='*70}")
    print(f"{'β':>6} | {'Reward (Mean±Std)':>20} | {'Violations':>10} | {'Peak kW':>10}")
    print("-" * 55)
    for beta in [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]:
        runs = [r for r in all_results if r['beta']==beta and r['lambda']==100.0]
        if not runs: continue
        rewards = [r['reward'] for r in runs]
        viols   = sum(r['violations'] for r in runs)
        peaks   = [r['peak_load'] for r in runs]
        print(f"{beta:>6.1f} | {np.mean(rewards):>9.1f} ± {np.std(rewards):>7.1f} | "
              f"{viols:>10d} | {np.mean(peaks):>10.2f}")

    print(f"\n{'='*70}")
    print("SWEEP 2: λ variation (β=6.0 fixed)")
    print(f"{'='*70}")
    print(f"{'λ':>6} | {'Reward (Mean±Std)':>20} | {'Violations':>10} | {'Peak kW':>10}")
    print("-" * 55)
    for lam in [1.0, 10.0, 50.0, 100.0, 200.0]:
        runs = [r for r in all_results if r['lambda']==lam and r['beta']==6.0]
        if not runs: continue
        rewards = [r['reward'] for r in runs]
        viols   = sum(r['violations'] for r in runs)
        peaks   = [r['peak_load'] for r in runs]
        print(f"{lam:>6.0f} | {np.mean(rewards):>9.1f} ± {np.std(rewards):>7.1f} | "
              f"{viols:>10d} | {np.mean(peaks):>10.2f}")

    # Optimal configs
    from collections import defaultdict
    grid = defaultdict(list)
    for r in all_results:
        grid[(r['beta'], r['lambda'])].append(r)

    print(f"\n{'='*70}\nOPTIMAL CONFIGURATIONS\n{'='*70}")
    safe = [(k,v) for k,v in grid.items() if sum(r['violations'] for r in v) == 0]
    if safe:
        best = max(safe, key=lambda x: np.mean([r['reward'] for r in x[1]]))
        print(f"  Best reward (0 violations): β={best[0][0]}, λ={best[0][1]}")
        print(f"    Reward: {np.mean([r['reward'] for r in best[1]]):.1f}")
        print(f"    Peak:   {np.mean([r['peak_load'] for r in best[1]]):.2f} kW")
    else:
        print("  No zero-violation configs found.")


def main():
    sweep_configs = []
    # Sweep 1: vary β, fix λ=100
    for beta in [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]:
        for seed in SEEDS:
            sweep_configs.append((beta, 100.0, seed))
    # Sweep 2: vary λ, fix β=6.0 (skip β=6,λ=100 — already above)
    for lam in [1.0, 10.0, 50.0, 200.0]:
        for seed in SEEDS:
            sweep_configs.append((6.0, lam, seed))

    total_runs = len(sweep_configs)
    est_hours  = total_runs * TIMESTEPS / (400 * 3600)  # ~400 steps/sec
    print(f"{'='*70}")
    print(f"β × λ SENSITIVITY ANALYSIS — {total_runs} runs × {TIMESTEPS:,} steps")
    print(f"Estimated time: ~{est_hours:.1f} hours")
    print(f"{'='*70}\n")

    # Check required files
    for f in [SCHEMA, EV_DATA, TIDE_MODEL]:
        if not os.path.exists(f):
            print(f"NOT FOUND: {f}"); sys.exit(1)

    all_results = []
    t_global = time.time()

    for i, (beta, lam, seed) in enumerate(sweep_configs):
        elapsed_total = time.time() - t_global
        if i > 0:
            rate = i / elapsed_total
            eta  = (total_runs - i) / rate / 60
            eta_str = f"ETA ~{eta:.0f} min"
        else:
            eta_str = ""

        print(f"  [{i+1:2d}/{total_runs}] β={beta:5.1f} λ={lam:6.1f} seed={seed}  {eta_str} ...",
              end="", flush=True)
        result = train_and_evaluate(beta, lam, seed)
        all_results.append(result)
        print(f"  reward={result['reward']:8.1f}  viol={result['violations']:3d}  "
              f"peak={result['peak_load']:.2f} kW  t={result['train_time']:.0f}s")

        # Save checkpoint after each run
        save_path = os.path.join(BASE_DIR, 'sensitivity_beta_lambda.json')
        with open(save_path, 'w') as f:
            json.dump({'config': {'seeds': SEEDS, 'timesteps': TIMESTEPS,
                                  'variant': VARIANT}, 'results': all_results},
                      f, indent=2, default=str)

    print_sweep_tables(all_results)
    print(f"\n✅ Saved to {save_path}")
    total_time = (time.time() - t_global) / 60
    print(f"Total time: {total_time:.1f} min")


if __name__ == '__main__':
    main()
