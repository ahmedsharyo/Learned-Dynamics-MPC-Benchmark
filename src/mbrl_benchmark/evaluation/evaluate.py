import time, numpy as np
from src.mbrl_benchmark.environments.pendulum import Pendulum,decode_observation,wrap_angle
from src.mbrl_benchmark.controllers.mpc import mpc_action

def evaluate(model=None,episodes=3,horizon=80,seed=0,plan_horizon=10,candidates=64,env_kwargs=None,uncertainty=0.,initial_states=None):
 returns=[]; lat=[]; successes=[]
 for ep in range(episodes):
  env=Pendulum(horizon=horizon,**(env_kwargs or {})); obs,_=env.reset(seed=seed+ep,state=initial_states[ep] if initial_states is not None else None); total=0.; stable=0
  for t in range(horizon):
   st=time.perf_counter(); action=mpc_action(decode_observation(obs),model,plan_horizon,candidates,seed+ep*10000+t,env,uncertainty);lat.append((time.perf_counter()-st)*1000);obs,r,done,_,_=env.step(action);total+=r; stable+=abs(float(wrap_angle(decode_observation(obs)[0])))<.2 and abs(float(decode_observation(obs)[1]))<1.
  returns.append(total); successes.append(stable/horizon>=.8)
 return {'mean_return':float(np.mean(returns)),'std_return':float(np.std(returns)),'worst_return':float(np.min(returns)),'success_rate':float(np.mean(successes)),'latency_ms_median':float(np.median(lat)),'latency_ms_p95':float(np.percentile(lat,95)),'returns':returns}
