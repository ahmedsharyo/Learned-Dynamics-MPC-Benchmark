import numpy as np

def wrap_angle(x): return (np.asarray(x)+np.pi)%(2*np.pi)-np.pi
def encode_state(state):
 t,w=np.asarray(state); return np.array([np.cos(t),np.sin(t),w],dtype=np.float32)
def decode_observation(obs): return np.array([np.arctan2(obs[1],obs[0]),obs[2]],dtype=np.float32)
class Pendulum:
 def __init__(self,dt=.05,max_speed=8.,max_torque=2.,m=1.,l=1.,g=10.,damping=.1,horizon=200):
     (self.dt,self.max_speed,self.max_torque,self.m,self.l,self.g,self.damping,self.horizon)=(dt,max_speed,max_torque,m,l,g,damping,horizon)
     self.rng=np.random.default_rng(); self.state=np.zeros(2); self.steps=0
 def reset(self,seed=None,state=None):
  self.rng=np.random.default_rng(seed)
  self.state=np.asarray(state if state is not None else [self.rng.uniform(-np.pi,np.pi),self.rng.uniform(-1,1)],dtype=np.float32)
  self.steps=0
  return encode_state(self.state),{}
 def step(self,action):
  u=float(np.clip(np.asarray(action).reshape(-1)[0],-self.max_torque,self.max_torque))
  th,w=self.state; cost=float(wrap_angle(th)**2+.1*w*w+.001*u*u)
  acc=3*self.g/(2*self.l)*np.sin(th)+3*u/(self.m*self.l**2)-self.damping*w
  w=float(np.clip(w+acc*self.dt,-self.max_speed,self.max_speed))
  th=float(wrap_angle(th+w*self.dt))
  self.state=np.array([th,w],dtype=np.float32)
  self.steps+=1
  return encode_state(self.state),-cost,self.steps>=self.horizon,False,{}
 def derivative(self,state,action):
  th,w=state; u=np.clip(action,-self.max_torque,self.max_torque); return np.array([w,3*self.g/(2*self.l)*np.sin(th)+3*u/(self.m*self.l**2)-self.damping*w])
