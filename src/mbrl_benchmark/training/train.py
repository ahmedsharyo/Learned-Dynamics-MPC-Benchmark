import time, numpy as np, torch
from torch import nn
from src.mbrl_benchmark.models.dynamics import DynamicsMLP

def train(dataset,steps=300,seed=0,device='cpu',rollout=1,width=64,checkpoint=None):
 torch.manual_seed(seed); dev=torch.device('mps' if device=='mps' and torch.backends.mps.is_available() else 'cpu'); model=DynamicsMLP(width).to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-3); s=torch.tensor(dataset.states,dtype=torch.float32,device=dev);a=torch.tensor(dataset.actions,dtype=torch.float32,device=dev);n=torch.tensor(dataset.next_states,dtype=torch.float32,device=dev); ids=dataset.episode_ids
 start=time.perf_counter()
 for _ in range(steps):
  if rollout<=1:
   ix=torch.randint(len(s),(128,),device=dev); pred=model(s[ix],a[ix]); loss=((pred-n[ix])**2).mean()
  else:
   eligible=np.array([i for i in range(len(ids)-rollout+1) if np.all(ids[i:i+rollout]==ids[i])]); ix=torch.as_tensor(np.random.choice(eligible,min(64,len(eligible))),device=dev); cur=s[ix]; losses=[]
   for k in range(rollout): cur=model(cur,a[ix+k]); losses.append(((cur-n[ix+k])**2).mean())
   loss=torch.stack(losses).mean()
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 model.training_seconds=time.perf_counter()-start
 if checkpoint: torch.save({'state_dict':model.cpu().state_dict(),'width':width,'seed':seed},checkpoint)
 return model
