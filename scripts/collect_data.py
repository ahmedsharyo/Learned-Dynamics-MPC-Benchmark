import argparse
from src.mbrl_benchmark.data.dataset import collect
p=argparse.ArgumentParser();p.add_argument('--transitions',type=int,default=1000);p.add_argument('--seed',type=int,default=0);p.add_argument('--output',default='results/data.npz');a=p.parse_args();d=collect(a.transitions,a.seed);d.save(a.output);print(f'saved {len(d.states)} transitions to {a.output}')
