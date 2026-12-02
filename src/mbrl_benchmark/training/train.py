import time, numpy as np, torch
from torch import nn
from mbrl_benchmark.models.dynamics import DynamicsMLP

def resolve_device(requested='auto'):
 """Resolve auto/cpu/mps/cuda and reject unavailable explicitly requested devices."""
 if requested == 'auto':
  if torch.cuda.is_available(): return torch.device('cuda')
  if hasattr(torch.backends,'mps') and torch.backends.mps.is_available(): return torch.device('mps')
  return torch.device('cpu')
 if requested == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA was requested but is unavailable')
 if requested == 'mps' and not (hasattr(torch.backends,'mps') and torch.backends.mps.is_available()): raise RuntimeError('MPS was requested but is unavailable')
 return torch.device(requested)

def train(dataset,steps=300,seed=0,device='auto',rollout=1,width=64,checkpoint=None,learning_rate=1e-3,batch_size=128):
 torch.manual_seed(seed)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
 dev=resolve_device(device); model=DynamicsMLP(width).to(dev); opt=torch.optim.Adam(model.parameters(),lr=learning_rate); s=torch.tensor(dataset.states,dtype=torch.float32,device=dev);a=torch.tensor(dataset.actions,dtype=torch.float32,device=dev);n=torch.tensor(dataset.next_states,dtype=torch.float32,device=dev); ids=dataset.episode_ids
 start=time.perf_counter()
 for _ in range(steps):
  if rollout<=1:
   ix=torch.randint(len(s),(batch_size,),device=dev); pred=model(s[ix],a[ix]); loss=((pred-n[ix])**2).mean()
  else:
   eligible=np.array([i for i in range(len(ids)-rollout+1) if np.all(ids[i:i+rollout]==ids[i])]); ix=torch.as_tensor(np.random.choice(eligible,min(64,len(eligible))),device=dev); cur=s[ix]; losses=[]
   for k in range(rollout): cur=model(cur,a[ix+k]); losses.append(((cur-n[ix+k])**2).mean())
   loss=torch.stack(losses).mean()
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 model.training_seconds=time.perf_counter()-start
 if checkpoint: torch.save({'state_dict':model.cpu().state_dict(),'width':width,'seed':seed},checkpoint)
 return model
