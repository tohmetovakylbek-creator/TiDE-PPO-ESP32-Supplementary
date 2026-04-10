"""
TiDE-Augmented CityLearn Environment Wrapper
Native Gymnasium API — compatible with SB3 2.x and CityLearn 2.3.1
"""
import gymnasium
import numpy as np
import torch
import os
from citylearn.citylearn import CityLearnEnv
from model_tide import TiDE


class TiDEAugmentedEnv(gymnasium.Env):
    metadata = {}

    def __init__(self, schema_path, ev_data_path, tide_model_path, variant='A'):
        super().__init__()
        assert variant in ('A', 'B', 'C')
        self.variant = variant
        self.input_window = 24

        self.env = CityLearnEnv(schema=schema_path)
        self._inject_evs(ev_data_path)

        self.device = torch.device('cpu')
        if variant in ('A', 'B'):
            self.tide = TiDE(input_dim=24, output_dim=24, hidden_size=64, num_layers=3)
            self.tide.load_state_dict(torch.load(tide_model_path, map_location=self.device))
            self.tide.eval()
            print(f"✅ TiDE модель загружена из {tide_model_path}")
            self.tide_latent_dim = 64
        else:
            self.tide = None
            self.tide_latent_dim = 0

        # Observation space
        base_dim = len(self.env.observation_space[0].low)
        if variant == 'A':
            extra = 64 + 2
        elif variant == 'B':
            extra = 24 + 2
        else:
            extra = 2

        self.obs_dim = base_dim + extra
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        # Action space: continuous [-1, 1] like CityLearn
        cl_act = self.env.action_space[0]
        self.action_space = gymnasium.spaces.Box(
            low=float(cl_act.low[0]),
            high=float(cl_act.high[0]),
            shape=(1,), dtype=np.float32
        )
        self.history_buffer = np.zeros(self.input_window, dtype=np.float32)
        print(f"📊 Ablation variant={variant}, obs_dim={self.obs_dim} (base={base_dim} + extra={extra})")

    def _inject_evs(self, csv_path):
        import pandas as pd
        from citylearn.energy_model import Battery
        df = pd.read_csv(csv_path)
        for b in self.env.buildings:
            ev = Battery(capacity=40.0, nominal_power=6.6, efficiency=0.9)
            ev.availability_profile = df['ev_availability'].values
            ev.energy_demand_profile = df['ev_energy_demand'].values
            ev._soc = [0.5]
            b.custom_ev = ev

    def _get_tide_output(self, current_val):
        if self.tide is None:
            return None
        self.history_buffer = np.roll(self.history_buffer, -1)
        self.history_buffer[-1] = current_val
        norm = (self.history_buffer - self.history_buffer.mean()) / (self.history_buffer.std() + 1e-5)
        t = torch.FloatTensor(norm).unsqueeze(0)
        with torch.no_grad():
            if self.variant == 'A':
                return self.tide.encode(t).squeeze(0).numpy()
            else:
                return self.tide(t).squeeze(0).numpy()

    def reset(self, seed=None, options=None):
        result = self.env.reset()
        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
        else:
            obs, info = result, {}
        self.history_buffer = np.zeros(self.input_window, dtype=np.float32)
        for b in self.env.buildings:
            b.custom_ev._soc = [0.5]
        return self._augment(obs), info

    def step(self, action):
        val = float(np.array(action).flatten()[0])
        cl_actions = [[val]] + [[0.0]] * (len(self.env.buildings) - 1)

        result = self.env.step(cl_actions)
        if len(result) == 5:
            next_obs, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            next_obs, reward, done, info = result
            terminated = done; truncated = False

        t = self.env.time_step
        for b in self.env.buildings:
            ev = b.custom_ev
            idx = t % len(ev.availability_profile)
            if ev.availability_profile[idx] == 0:
                ev._soc = [max(0.1, ev._soc[0] - 0.05)]

        aug = self._augment(next_obs)
        r = float(reward[0]) if isinstance(reward, (list, tuple)) else float(reward)
        return aug, r, bool(terminated), bool(truncated), info

    def _augment(self, obs):
        building_obs = np.array(obs[0]).flatten()
        b = self.env.buildings[0]
        t = max(0, self.env.time_step - 1)
        net_load = float(b.net_electricity_consumption[t]) if t < len(b.net_electricity_consumption) else 0.0
        ev_soc = float(b.custom_ev._soc[0])
        pl = len(b.custom_ev.availability_profile)
        ev_conn = 1.0 if b.custom_ev.availability_profile[self.env.time_step % pl] else 0.0

        if self.variant in ('A', 'B'):
            tide_out = self._get_tide_output(net_load)
            return np.concatenate([building_obs, tide_out, [ev_soc, ev_conn]]).astype(np.float32)
        else:
            self.history_buffer = np.roll(self.history_buffer, -1)
            self.history_buffer[-1] = net_load
            return np.concatenate([building_obs, [ev_soc, ev_conn]]).astype(np.float32)

    def close(self):
        pass
