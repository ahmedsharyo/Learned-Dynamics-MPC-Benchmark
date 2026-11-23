import json,yaml
from pathlib import Path
from src.mbrl_benchmark.data.dataset import collect
from src.mbrl_benchmark.training.train import train
from src.mbrl_benchmark.evaluation.evaluate import evaluate
c=yaml.safe_load(open('configs/smoke.yaml'));d=collect(c['transitions'],c['seed']);m=train(d,c['training_steps'],c['seed']);out={'status':'smoke verification, not main research comparison','transitions':len(d.states),'training_seconds':m.training_seconds,'learned_mpc':evaluate(m,c['evaluation_episodes'],c['evaluation_horizon'],c['seed'],c['planning_horizon'],c['candidates']),'nominal_mpc':evaluate(None,c['evaluation_episodes'],c['evaluation_horizon'],c['seed'],c['planning_horizon'],c['candidates'])};Path('results').mkdir(exist_ok=True);open('results/smoke.json','w').write(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
