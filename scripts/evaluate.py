import argparse,torch,json
from src.mbrl_benchmark.models.dynamics import DynamicsMLP
from src.mbrl_benchmark.evaluation.evaluate import evaluate
p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--episodes',type=int,default=5);p.add_argument('--output',default='results/evaluation.json');a=p.parse_args();m=None
if a.model:
 c=torch.load(a.model,map_location='cpu',weights_only=False);m=DynamicsMLP(c['width']);m.load_state_dict(c['state_dict'])
r=evaluate(m,episodes=a.episodes);open(a.output,'w').write(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
