import argparse
from mbrl_benchmark.data.dataset import Dataset
from mbrl_benchmark.training.train import train
p=argparse.ArgumentParser();p.add_argument('--data',default='results/data.npz');p.add_argument('--steps',type=int,default=300);p.add_argument('--rollout',type=int,default=1);p.add_argument('--device',choices=('auto','cpu','mps','cuda'),default='auto');p.add_argument('--output',default='results/model.pt');a=p.parse_args();m=train(Dataset.load(a.data),a.steps,device=a.device,rollout=a.rollout,checkpoint=a.output);print(f'trained in {m.training_seconds:.3f}s')
