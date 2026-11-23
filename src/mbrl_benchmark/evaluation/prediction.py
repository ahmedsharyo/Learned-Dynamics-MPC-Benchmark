import numpy as np, torch
from src.mbrl_benchmark.environments.pendulum import wrap_angle

def rollout_errors(model,data,horizons=(1,5,10,20,40)):
 out={h:[] for h in horizons}
 for start in range(len(data.states)):
  ep=data.episode_ids[start]; maxh=max(horizons); stop=start+maxh
  if stop>len(data.states) or not np.all(data.episode_ids[start:stop]==ep): continue
  state=torch.tensor(data.states[start:start+1],dtype=torch.float32)
  for k in range(maxh):
   state=model(state,torch.tensor(data.actions[start+k:start+k+1],dtype=torch.float32))
   if k+1 in out:
    err=state.detach().numpy()[0]-data.next_states[start+k]; err[0]=wrap_angle(err[0]); out[k+1].append(err.tolist())
 return {h:{'count':len(v),'rmse':float(np.sqrt(np.mean(np.square(v)))) if v else None} for h,v in out.items()}
