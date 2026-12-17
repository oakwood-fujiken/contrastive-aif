try:
  import gym
except ImportError:  # Newer setups only ship gymnasium; the spaces API we use is the same.
  import gymnasium as gym
import numpy as np
import torch
import threading

from PIL import Image

def make_env(suite='dmc', task_name='cartpole_balance', **kwargs):
    if suite == 'dmc':
      action_repeat = 2
      timelimit = 1000
      # Options of the other suites do not apply to DMC
      dmc_kwargs = {k: v for k, v in kwargs.items() if k not in ('action_repeat', 'minigrid_obs', 'time_limit', 'sticky_actions', 'seed')}
  
      if task_name == 'reacher_easy_13':
        env = DeepMindControlFixed(task_name, action_repeat = action_repeat, **dmc_kwargs)
      else:
        env = DeepMindControl(task_name, action_repeat = action_repeat, **dmc_kwargs)
  
      env = NormalizeActions(env)
      env = TimeLimit(env, timelimit)
    elif suite == 'minigrid_pixels':
      env = Minigrid(task_name, size=kwargs['grid_size'], pixels=True)
      env = OneHotAction(env)
    elif suite == 'minigrid':
      # Gymnasium MiniGrid (hard-exploration tasks: DoorKey, MultiRoom, KeyCorridor, FourRooms, ...)
      env = GymnasiumMinigrid(task_name, obs_mode=kwargs.get('minigrid_obs', 'partial'), seed=kwargs.get('seed'))
      env = OneHotAction(env)
      if kwargs.get('time_limit'):
        env = TimeLimit(env, int(kwargs['time_limit']))
    elif suite == 'atari':
      # Atari hard-exploration games (Montezuma's Revenge, Pitfall, Venture, PrivateEye, ...)
      env = Atari(task_name, action_repeat=kwargs.get('action_repeat') or 4,
                  sticky_actions=kwargs.get('sticky_actions', True), seed=kwargs.get('seed'))
      env = OneHotAction(env)
      env = TimeLimit(env, int(kwargs.get('time_limit') or 27000))
    elif suite == 'crafter':
      env = Crafter(task_name, seed=kwargs.get('seed'))
      env = OneHotAction(env)
      if kwargs.get('time_limit'):
        env = TimeLimit(env, int(kwargs['time_limit']))
    else:
      raise NotImplementedError(suite)
    return env

def load_array(path):
  """torch.load for the numpy arrays in preferred_states/ (torch>=2.6 defaults to weights_only=True)."""
  try:
    return torch.load(path, weights_only=False)
  except TypeError:  # torch < 1.13 has no weights_only argument
    return torch.load(path)

def is_legacy_minigrid(suite):
  """Only the original gym-minigrid suite returns 63x63 HWC frames that need padding."""
  return suite == 'minigrid_pixels'

def binarize_rewards(suite):
  """MiniGrid rewards decay with time; the agent has no clock, so positive rewards are mapped to 1."""
  return 'minigrid' in suite

def load_preferred_image(path, size=(64, 64)):
  """Loads a preferred observation (goal image) from .pt/.npy/.png/.jpg as a CHW uint8 array."""
  path = str(path)
  if path.endswith('.pt'):
    img = load_array(path)
    img = img.cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
  elif path.endswith('.npy'):
    img = np.load(path)
  else:
    img = np.asarray(Image.open(path).convert('RGB'))
  img = np.asarray(img)
  if img.dtype != np.uint8:
    # Accept both [0, 1] and [0, 255] float images.
    img = img * 255 if img.max() <= 1.0 else img
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
  if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
    img = img.transpose(1, 2, 0)
  if img.shape[:2] != tuple(size):
    img = np.asarray(Image.fromarray(img).resize(size[::-1], Image.BILINEAR))
  return img.transpose(2, 0, 1).copy()

def get_scaled_obs(timestep, device, is_minigrid=False,):
  if is_minigrid:
    obs = torch.nn.functional.pad(torch.from_numpy(timestep['image'] / 255 - 0.5 ).float().permute(2,0,1).to(device), (0, 1, 0, 1))
  else:
    obs = torch.from_numpy(timestep['image'] / 255 - 0.5).float().to(device) 
  return obs

class DeepMindControl:

  def __init__(self, name, action_repeat=1, size=(64, 64), camera=None, **kwargs):
    if name.startswith("point_mass"):
      domain = "point_mass"
      task = name.split('_')[-1]
    else:
      domain, task = name.split('_', 1)
    if domain == 'cup':  # Only domain with multiple words.
      domain = 'ball_in_cup'
    if isinstance(domain, str):
      from dm_control import suite
      self._env = suite.load(domain, task)
    else:
      assert task is None
      self._env = domain()
    self._action_repeat = action_repeat
    self._size = size
    if camera is None:
      camera = dict(quadruped=2).get(domain, 0)
    self._camera = camera

  @property
  def observation_space(self):
    spaces = {}
    for key, value in self._env.observation_spec().items():
      spaces[key] = gym.spaces.Box(
          -np.inf, np.inf, value.shape, dtype=np.float32)
    spaces['image'] = gym.spaces.Box(
        0, 255, self._size + (3,), dtype=np.uint8)
    return gym.spaces.Dict(spaces)

  @property
  def action_space(self):
    spec = self._env.action_spec()
    return gym.spaces.Box(spec.minimum, spec.maximum, dtype=np.float32)

  def step(self, action):
    assert np.isfinite(action).all(), action
    reward = 0
    for _ in range(self._action_repeat):
      time_step = self._env.step(action)
      reward += time_step.reward or 0
      if time_step.last():
        break
    obs = dict(time_step.observation)
    obs['image'] = self.render()
    done = time_step.last()
    info = {'discount': np.array(time_step.discount, np.float32)}
    return obs, reward, done, info

  def reset(self):
    time_step = self._env.reset()
    obs = dict(time_step.observation)
    obs['image'] = self.render()
    return obs

  def render(self, *args, **kwargs):
    if kwargs.get('mode', 'rgb_array') != 'rgb_array':
      raise ValueError("Only render mode 'rgb_array' is supported.")
    return self._env.physics.render(*self._size, camera_id=self._camera).transpose(2, 0, 1).copy()

class DeepMindControlFixed(DeepMindControl):
  def __init__(self, name, action_repeat=1, size=(64, 64), camera=None, visualize_reward=False, **kwargs):
    domain, task = name.split('_', 1)
    self._name = name
    self._visualize_reward = visualize_reward
    if domain == 'cup':  # Only domain with multiple words.
      domain = 'ball_in_cup'
    self.domain = domain
    self.load_env()
    self._action_repeat = action_repeat
    self._size = size
    if camera is None:
      camera = dict(quadruped=2).get(domain, 0)
    self._camera = camera

  def reset(self):
    self._env.close()
    from dm_control import suite
    self.load_env()
    time_step = self._env.reset()
    obs = dict(time_step.observation)
    obs['image'] = self.render()
    return obs

  def load_env(self):
    if self._name == 'reacher_easy_13':
      from dm_control import suite
      self._env = suite.load(domain_name="reacher", task_name="easy", task_kwargs={'random':13}, visualize_reward=self._visualize_reward)
    else:
      raise NotImplementedError()

class NormalizeActions:

  def __init__(self, env):
    self._env = env
    self._mask = np.logical_and(
        np.isfinite(env.action_space.low),
        np.isfinite(env.action_space.high))
    self._low = np.where(self._mask, env.action_space.low, -1)
    self._high = np.where(self._mask, env.action_space.high, 1)

  def __getattr__(self, name):
    return getattr(self._env, name)

  @property
  def action_space(self):
    low = np.where(self._mask, -np.ones_like(self._low), self._low)
    high = np.where(self._mask, np.ones_like(self._low), self._high)
    return gym.spaces.Box(low, high, dtype=np.float32)

  def step(self, action):
    original = (action + 1) / 2 * (self._high - self._low) + self._low
    original = np.where(self._mask, original, action)
    return self._env.step(original)

class TimeLimit:

  def __init__(self, env, duration):
    self._env = env
    self._duration = duration
    self._step = None

  def __getattr__(self, name):
    return getattr(self._env, name)

  def step(self, action):
    assert self._step is not None, 'Must reset environment.'
    obs, reward, done, info = self._env.step(action)
    self._step += 1
    if self._step >= self._duration:
      done = True
      if 'discount' not in info:
        info['discount'] = np.array(1.0).astype(np.float32)
      self._step = None
    return obs, reward, done, info

  def reset(self):
    self._step = 0
    return self._env.reset()

class SelectAction:

  def __init__(self, env, key):
    self._env = env
    self._key = key

  def __getattr__(self, name):
    return getattr(self._env, name)

  def step(self, action):
    return self._env.step(action[self._key])

class OneHotAction:

  def __init__(self, env):
    # Duck-typed so that both gym and gymnasium Discrete spaces are accepted.
    assert hasattr(env.action_space, 'n'), env.action_space
    self._env = env
    self._fallback_random = np.random.RandomState(seed=None)

  def __getattr__(self, name):
    return getattr(self._env, name)

  @property
  def action_space(self):
    shape = (self._env.action_space.n,)
    space = gym.spaces.Box(low=0, high=1, shape=shape, dtype=np.float32)
    space.sample = self._sample_action
    return space

  def step(self, action):
    index = int(np.argmax(action))
    reference = np.zeros_like(action)
    reference[index] = 1
    if not np.allclose(reference, action):
      raise ValueError(f'Invalid one-hot action:\n{action}')
    return self._env.step(index)

  def reset(self):
    return self._env.reset()

  def _sample_action(self):
    actions = self._env.action_space.n
    rng = getattr(self._env, '_random', None) or self._fallback_random
    index = rng.randint(0, actions)
    reference = np.zeros(actions, dtype=np.float32)
    reference[index] = 1.0
    return reference

class Minigrid:

  LOCK = threading.Lock()

  def __init__(
      self, name, random=False, size=None, pixels=False):
    import gym
    import gym_minigrid

    self._task_name = name
    task_name = ''.join(word.title() for word in name.split('_'))

    env_name = f'MiniGrid-{task_name}'
    if random:
      env_name += '-Random'
    if size is not None:
      env_name += f'-{size}'
    env_name += '-v0'

    with self.LOCK:
        self._env = gym.make(env_name)
        if pixels:
          self._env = gym_minigrid.wrappers.RGBImgPartialObsWrapper(self._env, tile_size=9) # Get pixel observations

    self._action_repeat = 1
    self._size = size
    shape = self._env.observation_space.shape
    self._shape = shape
    self._random = np.random.RandomState(seed=None)
    self._env_name = env_name
    if self._task_name == 'empty':
      self.goal_poses = { 0: load_array(f'preferred_states/empty_goal_dir_0.pt')*255,
                          1: load_array(f'preferred_states/empty_goal_dir_1.pt')*255}

  @property
  def observation_space(self):
    return self._env.observation_space

  @property
  def action_space(self):
    return self._env.action_space

  def close(self):
    return self._env.close()

  def reset(self):
    with self.LOCK:
      return self._env.reset()

  def step(self, action):
    timestep, rew, done, info = self._env.step(action)
    # If we don't do this, the goal green square is not visible under the red arrow
    if self._task_name == 'empty' and rew > 0.:
        timestep['image'] = self.goal_poses[self._env.unwrapped.agent_dir]

    return (timestep, rew, done, info) 

  def render(self, mode='human'):
    return self._env.render(mode)


class _GymnasiumImageEnv:
  """Base class exposing gymnasium-style envs through the old gym API used by main.py.

  Observations are dicts with an 'image' entry of shape (3, 64, 64), dtype uint8,
  i.e. the same layout as the DMC wrappers, so get_scaled_obs(is_minigrid=False) applies.
  """

  _size = (64, 64)

  @property
  def observation_space(self):
    return gym.spaces.Dict({'image': gym.spaces.Box(0, 255, (3,) + self._size, dtype=np.uint8)})

  @property
  def action_space(self):
    return self._env.action_space

  def close(self):
    return self._env.close()

  def _resize(self, img, interpolation=None):
    import cv2
    if img.shape[:2] != self._size:
      interpolation = cv2.INTER_AREA if interpolation is None else interpolation
      img = cv2.resize(img, self._size[::-1], interpolation=interpolation)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


class GymnasiumMinigrid(_GymnasiumImageEnv):
  """MiniGrid (gymnasium, `minigrid` package) with 64x64 pixel observations.

  task: either the short name (e.g. 'DoorKey-8x8', 'MultiRoom-N4-S5', 'KeyCorridorS3R2',
  'FourRooms', 'ObstructedMaze-1Dlhb') or the full id ('MiniGrid-DoorKey-8x8-v0').
  obs_mode: 'partial' (egocentric 7x7 view, as in the paper) or 'full' (top-down view of the grid).
  """

  def __init__(self, name, obs_mode='partial', seed=None):
    import gymnasium
    import minigrid  # noqa: F401  (registers the MiniGrid-* ids)
    from minigrid.wrappers import RGBImgPartialObsWrapper, RGBImgObsWrapper

    env_id = name
    if not env_id.startswith('MiniGrid-') and not env_id.startswith('BabyAI-'):
      env_id = 'MiniGrid-' + env_id
    if not env_id.rsplit('-', 1)[-1].startswith('v'):
      env_id += '-v0'
    self._env_name = env_id
    self._obs_mode = obs_mode
    self._raw_env = gymnasium.make(env_id)
    if obs_mode == 'partial':
      # 7 tiles * 9 px = 63 px, padded to 64 (as in the original setup)
      self._env = RGBImgPartialObsWrapper(self._raw_env, tile_size=9)
    elif obs_mode == 'full':
      width = self._raw_env.unwrapped.width
      self._env = RGBImgObsWrapper(self._raw_env, tile_size=max(1, int(np.ceil(64 / width))))
    else:
      raise ValueError(obs_mode)
    self._action_repeat = 1
    self._random = np.random.RandomState(seed=seed)
    self._seed = seed
    self._first_reset = True

  def _process(self, obs):
    img = obs['image']
    if self._obs_mode == 'partial':
      img = self._show_goal_under_agent(img)
      pad_h, pad_w = max(0, 64 - img.shape[0]), max(0, 64 - img.shape[1])
      img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)))
    return {'image': self._resize(img)}

  def _show_goal_under_agent(self, img):
    # In the egocentric view MiniGrid hides the object under the agent, so the green goal tile
    # disappears when the agent reaches it. Paint it back (as the original 'empty' preferred states do).
    from minigrid.core.grid import Grid
    from minigrid.core.world_object import Goal
    base = self._env.unwrapped
    if not isinstance(base.grid.get(*base.agent_pos), Goal):
      return img
    img = img.copy()
    tile, view = self._env.tile_size, base.agent_view_size
    x0, y0 = (view // 2) * tile, (view - 1) * tile
    # In the egocentric view the agent always faces up (dir 3) and its cell is visible (highlighted).
    img[y0:y0 + tile, x0:x0 + tile] = Grid.render_tile(Goal(), agent_dir=3, highlight=True, tile_size=tile)
    return img

  def reset(self):
    seed = self._seed if self._first_reset else None
    self._first_reset = False
    obs, _ = self._env.reset(seed=seed)
    return self._process(obs)

  def step(self, action):
    obs, rew, terminated, truncated, info = self._env.step(action)
    info = dict(info, discount=np.array(0.0 if terminated else 1.0, np.float32),
                agent_pos=tuple(self._env.unwrapped.agent_pos))
    return self._process(obs), rew, terminated or truncated, info

  def render(self, *args, **kwargs):
    return self._env.unwrapped.get_frame()

  def preferred_obs(self, agent_dir=0):
    """Observation seen when standing on the goal tile, for tasks with a green Goal square.

    Can be used as the preferred observation for (contrastive) active inference.
    Returns a (3, 64, 64) uint8 array, or raises if the task has no Goal object.
    """
    from minigrid.core.world_object import Goal
    self.reset()
    base = self._env.unwrapped
    goal_pos = None
    for x in range(base.grid.width):
      for y in range(base.grid.height):
        if isinstance(base.grid.get(x, y), Goal):
          goal_pos = (x, y)
    if goal_pos is None:
      raise NotImplementedError(f'{self._env_name} has no Goal tile: pass --preferred-obs explicitly.')
    base.agent_pos = goal_pos
    base.agent_dir = agent_dir
    obs = self._env.observation(base.gen_obs())
    self._first_reset = True  # don't let this probe consume the user-provided seed
    return self._process(obs)['image']


class Atari(_GymnasiumImageEnv):
  """Atari 2600 via ale-py / gymnasium, 64x64 RGB observations, Dreamer-style settings.

  task: snake_case or CamelCase game name, e.g. 'montezuma_revenge', 'pitfall', 'private_eye',
  'venture', 'gravitar', 'solaris', 'freeway'.
  """

  def __init__(self, name, action_repeat=4, sticky_actions=True, seed=None):
    import gymnasium
    import ale_py
    gymnasium.register_envs(ale_py)
    game = name if '_' not in name and name[:1].isupper() else ''.join(w.title() for w in name.split('_'))
    self._env_name = f'ALE/{game}-v5'
    # Frame skipping is done by ALE (max-pooling is not needed at 64x64 for these games).
    self._env = gymnasium.make(self._env_name, frameskip=action_repeat,
                               repeat_action_probability=0.25 if sticky_actions else 0.0,
                               full_action_space=False, max_episode_steps=None,
                               max_num_frames_per_episode=108000)
    self._action_repeat = action_repeat
    self._random = np.random.RandomState(seed=seed)
    self._seed = seed
    self._first_reset = True

  def _process(self, obs):
    return {'image': self._resize(obs)}

  def reset(self):
    seed = self._seed if self._first_reset else None
    self._first_reset = False
    obs, _ = self._env.reset(seed=seed)
    return self._process(obs)

  def step(self, action):
    obs, rew, terminated, truncated, info = self._env.step(action)
    info = dict(info, discount=np.array(0.0 if terminated else 1.0, np.float32))
    return self._process(obs), rew, terminated or truncated, info

  def render(self, *args, **kwargs):
    return self._env.render()


class Crafter(_GymnasiumImageEnv):
  """Crafter (Hafner, 2021): open-ended survival benchmark with 22 achievements to discover.

  task: 'reward' (sparse achievement rewards + health) or 'noreward'.
  Achievement unlocks are counted in info['achievements'] and logged by main.py.
  """

  def __init__(self, name='reward', seed=None):
    import crafter
    assert name in ('reward', 'noreward'), name
    self._env = crafter.Env(size=self._size, reward=(name == 'reward'), seed=seed)
    self._action_repeat = 1
    self._random = np.random.RandomState(seed=seed)

  @property
  def action_space(self):
    return gym.spaces.Discrete(self._env.action_space.n)

  def reset(self):
    return {'image': self._resize(self._env.reset())}

  def step(self, action):
    obs, rew, done, info = self._env.step(action)
    return {'image': self._resize(obs)}, rew, done, info

  def render(self, *args, **kwargs):
    return self._env.render()
