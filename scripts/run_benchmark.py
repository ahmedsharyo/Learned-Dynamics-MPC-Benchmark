"""Seeded matched benchmark; select an optional profile with --config."""
import argparse, json, time
from pathlib import Path
import yaml, numpy as np
from mbrl_benchmark.data.dataset import collect, split_episodes
from mbrl_benchmark.training.train import train, resolve_device
from mbrl_benchmark.models.ensemble import train_ensemble
from mbrl_benchmark.evaluation.evaluate import evaluate
from mbrl_benchmark.evaluation.prediction import rollout_errors

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/research.yaml')
parser.add_argument('--device', choices=('auto','cpu','mps','cuda'))
parser.add_argument('--output', default='results/benchmark.json')
args = parser.parse_args()
c = yaml.safe_load(open(args.config))
device = args.device or c.get('device','auto')
resolved_device = str(resolve_device(device))
runs = []
for seed in c['seeds']:
 d=collect(c['transitions'],seed); train_d,_,test_d=split_episodes(d,seed); rng=np.random.default_rng(seed+9000); starts=[np.array([rng.uniform(-np.pi,np.pi),rng.uniform(-1,1)]) for _ in range(c['episodes'])]
 models=[]
 for roll in (1,5):
  began=time.perf_counter(); m=train(train_d,c['training_steps'],seed,device=device,rollout=roll,width=c.get('width',64),learning_rate=c.get('learning_rate',1e-3),batch_size=c.get('batch_size',128)); elapsed=time.perf_counter()-began; models.append((f'learned_rollout_{roll}',m,0.))
  runs.append({'seed':seed,'variant':f'learned_rollout_{roll}','training_seconds':elapsed,'prediction':rollout_errors(m,test_d),'control':evaluate(m,c['episodes'],c['horizon'],seed,c['planning_horizon'],c['candidates'],initial_states=starts)})
 ensemble=train_ensemble(train_d,c.get('ensemble_size',3),c['training_steps'],seed,device=device); models.extend([('ensemble_mean',ensemble,0.),('uncertainty_penalty',ensemble,c['uncertainty_penalty'])]); models.insert(0,('nominal',None,0.))
 for name,model,penalty in models:
  if name.startswith('learned_rollout_'): continue
  runs.append({'seed':seed,'variant':name,'control':evaluate(model,c['episodes'],c['horizon'],seed,c['planning_horizon'],c['candidates'],uncertainty=penalty,initial_states=starts)})
  if name=='nominal':
   for scale in (.75,1.25,1.5):
    kw={'m':scale,'l':1.,'g':10.,'damping':.1,'max_torque':2.}; runs.append({'seed':seed,'variant':'ood_mass','mass_scale':scale,'control':evaluate(None,c['episodes'],c['horizon'],seed,c['planning_horizon'],c['candidates'],env_kwargs=kw,initial_states=starts)})
out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'config':c,'requested_device':device,'resolved_device':resolved_device,'runs':runs,'status':'completed measurements'},indent=2))
from mbrl_benchmark.plotting.plots import make_plots
make_plots(args.output, str(out.parent/'figures'))
print(f'wrote {out} and {out.parent / "figures"}')
