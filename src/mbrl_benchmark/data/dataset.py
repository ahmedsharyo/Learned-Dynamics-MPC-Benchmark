from dataclasses import dataclass
import numpy as np
from src.mbrl_benchmark.environments.pendulum import Pendulum,decode_observation
@dataclass
class Dataset:
 states:np.ndarray; actions:np.ndarray; next_states:np.ndarray; episode_ids:np.ndarray
 def save(self,path): np.savez_compressed(path,states=self.states,actions=self.actions,next_states=self.next_states,episode_ids=self.episode_ids)
 @classmethod
 def load(cls,path):
  d=np.load(path); return cls(*(d[k] for k in ('states','actions','next_states','episode_ids')))
def collect(transitions=1000,seed=0,env_kwargs=None):
 env=Pendulum(**(env_kwargs or {})); S=[];A=[];N=[];E=[]; ep=0
 while len(S)<transitions:
  obs,_=env.reset(seed=seed+ep); done=False
  while not done and len(S)<transitions:
   s=decode_observation(obs);
   a=np.array([env.rng.uniform(-env.max_torque,env.max_torque)])
   nxt,_,done,_,_=env.step(a)
   S.append(s);A.append(a);N.append(decode_observation(nxt));E.append(ep);obs=nxt
  ep+=1
 return Dataset(np.array(S),np.array(A),np.array(N),np.array(E))
def split_episodes(data,seed=0,fracs=(.7,.15,.15)):
 ids=np.unique(data.episode_ids); rng=np.random.default_rng(seed); rng.shuffle(ids);
 a=int(len(ids)*fracs[0])
 b=int(len(ids)*(fracs[0]+fracs[1]))
 return [subset(data,ids[x:y]) for x,y in ((0,a),(a,b),(b,len(ids)))]
def subset(d,ids):
 ix=np.isin(d.episode_ids,ids); return Dataset(d.states[ix],d.actions[ix],d.next_states[ix],d.episode_ids[ix])
