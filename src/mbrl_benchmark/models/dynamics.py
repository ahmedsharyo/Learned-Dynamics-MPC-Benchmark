import torch
from torch import nn
class DynamicsMLP(nn.Module):
 def __init__(self,width=64):
  super().__init__(); self.net=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
 def forward(self,state,action):
  p=state+self.net(torch.cat((state,action),-1)); return torch.stack((torch.atan2(torch.sin(p[...,0]),torch.cos(p[...,0])),p[...,1]),-1)
