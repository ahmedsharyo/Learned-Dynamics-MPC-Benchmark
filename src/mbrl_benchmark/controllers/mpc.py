import numpy as np
from src.mbrl_benchmark.environments.pendulum import wrap_angle

def mpc_action(state,model=None,horizon=15,candidates=128,seed=0,env=None,uncertainty=0.):
 rng=np.random.default_rng(seed); torque=env.max_torque if env else 2.; acts=rng.uniform(-torque,torque,(candidates,horizon)); s=np.repeat(np.asarray(state)[None,:],candidates,axis=0); cost=np.zeros(candidates)
 for t in range(horizon):
  u=acts[:,t]
  if model is None:
   e=env
   th,w=s.T; acc=3*(e.g if e else 10)/(2*(e.l if e else 1))*np.sin(th)+3*u/((e.m if e else 1)*(e.l if e else 1)**2)-(e.damping if e else .1)*w; w=np.clip(w+acc*(e.dt if e else .05),-(e.max_speed if e else 8),e.max_speed if e else 8); th=wrap_angle(th+w*(e.dt if e else .05)); s=np.stack((th,w),1); var=0.
  elif hasattr(model,'models'):
   import torch
   with torch.no_grad():
    st=torch.as_tensor(s,dtype=torch.float32); ac=torch.as_tensor(u[:,None],dtype=torch.float32); ps=torch.stack([m(st,ac) for m in model.models]); s=ps.mean(0).cpu().numpy(); var=ps.var(0,unbiased=False).mean(-1).cpu().numpy()
  else:
   import torch
   with torch.no_grad(): s=model(torch.as_tensor(s,dtype=torch.float32),torch.as_tensor(u[:,None],dtype=torch.float32)).cpu().numpy()
   var=0.
  cost+=wrap_angle(s[:,0])**2+.1*s[:,1]**2+.001*u*u+uncertainty*var
 return np.array([acts[cost.argmin(),0]],dtype=np.float32)
