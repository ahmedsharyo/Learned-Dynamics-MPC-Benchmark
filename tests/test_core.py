import numpy as np
from src.mbrl_benchmark.environments.pendulum import wrap_angle,encode_state,decode_observation,Pendulum
from src.mbrl_benchmark.data.dataset import collect,split_episodes

def test_state_roundtrip():
 s=np.array([2.7,.4]); assert np.allclose(decode_observation(encode_state(s)),s)
def test_wrap(): assert np.isclose(wrap_angle(4),4-2*np.pi)
def test_dataset_splits_episode_ids():
 d=collect(500,3); parts=split_episodes(d)
 sets=[set(np.unique(x.episode_ids)) for x in parts]; assert not sets[0]&sets[1] and not sets[1]&sets[2]
def test_bounds_and_done():
 e=Pendulum(horizon=1);e.reset(seed=0);_,_,done,_,_=e.step([100]);assert done
