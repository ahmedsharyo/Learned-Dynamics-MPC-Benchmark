"""Optional SAC baseline using Stable-Baselines3, when installed."""
import argparse
try:
 import gymnasium as gym
 from stable_baselines3 import SAC
except ImportError as e: raise SystemExit('Install project extra: pip install -e ".[research]"') from e
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=50000);p.add_argument('--seed',type=int,default=0);p.add_argument('--output',default='results/sac');a=p.parse_args();env=gym.make('Pendulum-v1');m=SAC('MlpPolicy',env,seed=a.seed,verbose=1);m.learn(a.steps);m.save(a.output);print(f'trained {a.steps} interactions')
