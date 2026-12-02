"""Small independently seeded dynamics ensemble."""
from mbrl_benchmark.training.train import train
class DynamicsEnsemble:
 def __init__(self,models): self.models=models
 def predict(self,state,action):
  import torch
  with torch.no_grad():
   s=torch.as_tensor(state,dtype=torch.float32);a=torch.as_tensor(action,dtype=torch.float32);preds=[m(s,a) for m in self.models]
  return torch.stack(preds),torch.stack(preds).var(dim=0,unbiased=False).mean(dim=-1)
def train_ensemble(dataset,size=3,steps=300,seed=0,device='auto',**train_kwargs):
 return DynamicsEnsemble([train(dataset,steps,seed+i,device,**train_kwargs) for i in range(size)])
