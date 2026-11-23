from pathlib import Path
import json
import matplotlib.pyplot as plt

def make_plots(metrics='results/benchmark.json',outdir='reports/figures'):
 data=json.load(open(metrics)); Path(outdir).mkdir(parents=True,exist_ok=True); runs=data['runs']; names=sorted({r['variant'] for r in runs if 'control' in r}); means=[];std=[]
 for n in names:
  vals=[r['control']['mean_return'] for r in runs if r['variant']==n and 'control'in r]; means.append(sum(vals)/len(vals));std.append((sum((v-means[-1])**2 for v in vals)/len(vals))**.5)
 plt.figure(figsize=(10,4));plt.bar(names,means,yerr=std);plt.ylabel('Mean episode return');plt.xticks(rotation=30,ha='right');plt.tight_layout();plt.savefig(f'{outdir}/returns.png',dpi=160);plt.close()
 plt.figure(figsize=(6,4))
 for r in runs:
  if r.get('variant')=='ood_mass': plt.scatter(r['mass_scale'],r['control']['mean_return'],label=f"seed {r['seed']}")
 plt.xlabel('Pendulum mass scale');plt.ylabel('Nominal MPC return');plt.tight_layout();plt.savefig(f'{outdir}/ood_mass.png',dpi=160);plt.close()
