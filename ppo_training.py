import json
import warnings
import sys
import gymnasium as gym
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.env_util import make_vec_env, DummyVecEnv
from stable_baselines3.common.policies import obs_as_tensor
import matplotlib
import matplotlib.patches as patches
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import numpy as np
import random
import os
import torch
import torch.nn as nn
import argparse
from types import SimpleNamespace

try:
    matplotlib.use('TkAgg')
except:
    print("error when doing matplotlib.use('TkAgg')")
import optuna
import zipfile
import gzip
from joblib import Parallel, delayed
import map_generator
from stable_baselines3.common.save_util import save_to_zip_file
import time
from stable_baselines3.common.callbacks import BaseCallback

DEFAULT_SEED = 222
DEFAULT_NUMBER_TRAINING_STEPS = 800
DEFAULT_RANDOM_INITIAL_POSITION = False
DEFAULT_GAMMA = 1
DEFAULT_CLIP_RANGE = 0.1
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_ENT_COEF = 0.02
DEFAULT_BATCH_SIZE = 128
LOG_FILE_NAME = "training-log.json"
NB_ACTIONS = 4
MOTION_TABLE = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
DEFAULT_OPTUNA_TRIALS = 2
DEFAULT_NET_SIZE = "tiny"


def get_max_episode_length(config):
    return config.world_x_size * config.world_y_size


def open_maybe_zip(file_name, mode="r", *args, **kwargs):
    dir_name = os.path.dirname(file_name)
    gzip_file_name = file_name + ".gz"
    zip_dir_name = dir_name + ".zip"
    if not os.path.exists(file_name) and os.path.exists(gzip_file_name):
        return gzip.open(gzip_file_name, mode, *args, **kwargs)
    elif not os.path.exists(file_name) and os.path.exists(zip_dir_name):
        zipped_file = zipfile.ZipFile(zip_dir_name, "r")
        return zipped_file.open(os.path.basename(file_name), "r", *args, **kwargs)
    else:
        return open(file_name, mode, *args, **kwargs)


class EpisodesPerSecondCallback(BaseCallback):
    def __init__(self, model, config, dir_name, check_freq, verbose=1):
        super(EpisodesPerSecondCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.start_time = time.time()
        self.episode_count_prev = 0
        self.episode_count = 0
        self.step_count_prev = 0
        self.step_count = 0

        self.model = model
        self.config = config
        self.last_model_save = 0
        self.dir_name = dir_name

    def save_model(self):
        model_name = os.path.join(self.dir_name, f"full_model_e{self.episode_count}.zip")
        self.model.save(model_name)
        print(f"saved {model_name}")

    def _on_step(self) -> bool:
        if self.locals['dones'][0]:
            self.episode_count += 1
            if self.config.save_interval is not None and (
                    self.episode_count - self.last_model_save) >= self.config.save_interval:
                self.save_model()
                self.last_model_save = self.episode_count

        if self.n_calls % self.check_freq == 0:
            current_time = time.time()
            elapsed_time = current_time - self.start_time
            episodes_this_period = self.episode_count - self.episode_count_prev
            eps = episodes_this_period / elapsed_time
            step_this_period = self.num_timesteps - self.step_count_prev
            sps = step_this_period / elapsed_time

            print(f"Episodes/Steps per second: {eps:.2f} {sps:.2f}")

            # Reset for next period
            self.start_time = current_time
            self.step_count_prev = self.num_timesteps
            self.episode_count_prev = self.episode_count
        return True


class GridWorld:
    def __init__(self, config=None):
        self.config = config
        self.reset()

    def reset(self, seed=None):
        if self.config.fixed_prob_dist:
            print("reset, fixed")
            self.prob_dist = np.array(self.config.prob_dist).reshape(
                (self.config.world_x_size, self.config.world_y_size))
            self.prob_dist = self.prob_dist.transpose()
            return

        assert seed is None
        if config.nb_poc is None:
            self.prob_dist = np.random.random(size=(self.config.world_x_size, self.config.world_y_size))
            self.prob_dist = self.prob_dist / self.prob_dist.sum()
        else:
            self.prob_dist = map_generator.generate_prob_map_without_seed(self.config)
            self.prob_dist = self.prob_dist.transpose()

    def plot_and_save_prob_dist(self, dir_name):
        plt.imshow(self.prob_dist, cmap='plasma', interpolation='nearest')
        plt.colorbar()
        plt.savefig(dir_name + "/prob_dist_plot.png", bbox_inches='tight')

    def get_as_vector(self):
        return self.prob_dist.copy().reshape((self.config.world_x_size * self.config.world_y_size))


PENALTY_COEF = 3


class DroneWorldEnv(gym.Env):
    def __init__(self, config):
        self.config = config
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0,
                                                shape=(config.world_x_size * config.world_y_size + 2,),
                                                dtype=np.float32)
        self.action_space = gym.spaces.Discrete(NB_ACTIONS)
        self.dir_name = get_dir_name_from_config(config)
        self.visited_cells = []
        self.log_file = None
        self.reward_log_file = None
        self.log_file_name = self.dir_name + "/" + LOG_FILE_NAME
        if not os.path.exists(self.dir_name):
            os.makedirs(self.dir_name, exist_ok=True)
        self.episode_count = 0

    def reset(self, seed=None):
        if self.config.random_initial_position:
            self.drone_x = np.random.randint(0, self.config.world_x_size)
            self.drone_y = np.random.randint(0, self.config.world_y_size)
        else:
            self.drone_x = self.config.initial_drone_x
            self.drone_y = self.config.initial_drone_y

        warnings.warn("seed not used")
        self.visited_cells = []
        self.episode_fixed_length = get_max_episode_length(self.config)
        self.step_count = 0
        self.cumulative_prob = []
        self.expected_search_time = []
        self.world = GridWorld(self.config)

        self.record_visited_cell()

        self.write_log(dict(type="reset", x=self.drone_x, y=self.drone_y, state=self.get_state_as_list(), reward=None))
        return self.get_state(), {}

    def get_state(self):
        res = np.concatenate((np.array([self.drone_x, self.drone_y]), self.world.get_as_vector()))
        return res

    def get_state_as_list(self):
        state_list = [self.drone_x, self.drone_y] + self.world.prob_dist.flatten().tolist()
        return state_list

    def step(self, action):
        if self.step_count == 0:
            self.episode_count += 1

        self.step_count += 1
        dx, dy = MOTION_TABLE[action]
        xx = self.drone_x + dx
        yy = self.drone_y + dy
        in_bounds = (0 <= xx < self.config.world_x_size and 0 <= yy < self.config.world_y_size)
        if in_bounds:
            self.drone_x = xx
            self.drone_y = yy
        reward, done, truncated = self.compute_reward(in_bounds)

        next_state = self.get_state()
        self.write_log(dict(type="step", action=int(action), action_dir=(dx, dy),
                            x=self.drone_x, y=self.drone_y, state=self.get_state_as_list(), reward=reward,
                            truncated=truncated, done=done))
        if truncated or done:
            self.write_reward_log(reward)
        return (next_state, reward, done, truncated, {})

    def compute_reward(self, in_bounds):
        if self.step_count < self.episode_fixed_length:
            if in_bounds:
                reward = 0
                self.record_visited_cell()
                done = False
                truncated = False

            else:
                reward = -sum(self.expected_search_time) - PENALTY_COEF * (self.episode_fixed_length + 1) * (
                            1 - sum(self.cumulative_prob))
                done = False
                truncated = True

        elif self.step_count == self.episode_fixed_length:
            self.record_visited_cell()
            if sum(self.cumulative_prob) == 1:
                reward = -sum(self.expected_search_time)
            else:
                reward = -sum(self.expected_search_time) - PENALTY_COEF * (self.episode_fixed_length + 1) * (
                            1 - sum(self.cumulative_prob))
            done = True
            truncated = False

        elif self.step_count > self.episode_fixed_length:
            raise RuntimeError("this should not happen")
            done = False
            truncated = True
            reward = -11

        warnings.warn("put back asssert:")
        return reward, done, truncated

    def record_visited_cell(self):
        self.cumulative_prob.append(self.world.prob_dist[self.drone_x, self.drone_y])
        self.expected_search_time.append(self.world.prob_dist[self.drone_x, self.drone_y] * (self.step_count))
        self.world.prob_dist[self.drone_x, self.drone_y] = 0
        self.visited_cells.append((self.drone_x, self.drone_y))

    def write_reward_log(self, reward):
        self.reward_log_file.write(str(reward) + "\n")
        self.reward_log_file.flush()

    def write_log(self, data):
        if self.log_file_name is None:
            return
        if self.log_file_name.endswith(".json"):
            log_file_name_prefix = self.log_file_name.replace(".json", "")
            log_file_name_suffix = ".json"
        else:
            log_file_name_prefix = self.log_file_name
            log_file_name_suffix = ""

        if self.reward_log_file is None:
            if self.config.compress:
                if not self.config.reward_log_only:
                    self.log_file = gzip.open(self.log_file_name + ".gz", "wt", compresslevel=3)
                self.reward_log_file = gzip.open(log_file_name_prefix + "-reward" + log_file_name_suffix + ".gz", "wt",
                                                 compresslevel=3)
            else:
                if not self.config.reward_log_only:
                    self.log_file = open(self.log_file_name, "w")
                self.reward_log_file = open(log_file_name_prefix + "-reward" + log_file_name_suffix, "w")
            print(f"+ logging using name: {self.log_file_name}")

        if self.log_file is not None:
            json.dump(data, self.log_file)
            self.log_file.write("\n")
            self.log_file.flush()

    def close_log(self):
        if self.log_file is not None:
            self.log_file.close()
        if self.reward_log_file is not None:
            self.reward_log_file.close()


def parse_args(arg_list=sys.argv[1:]):
    unused, map_config_as_dict, remaining_args = map_generator.parse_map_args(arg_list)
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--number-training-steps', type=int, default=DEFAULT_NUMBER_TRAINING_STEPS)
    parser.add_argument('--gamma', type=float, default=DEFAULT_GAMMA)
    parser.add_argument('--clip-range', type=float, default=DEFAULT_CLIP_RANGE)
    parser.add_argument('--learning-rate', type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument('--ent-coef', type=float, default=DEFAULT_ENT_COEF)
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--fixed-prob-dist', action="store_true", default=False)
    parser.add_argument('--random-initial-position', action='store_true', default=DEFAULT_RANDOM_INITIAL_POSITION,
                        help='Flag to randomly initialize the initial position of the drone')
    parser.add_argument('--compress', action='store_true', default=False, help='compress log file')
    parser.add_argument('--reward-log-only', action='store_true', default=False,
                        help='only write reward log (not longer one)')
    parser.add_argument('--dir-prefix', type=str, default="", help='prefix for the result directory')
    parser.add_argument('--optuna', action='store_true', default=False, help='run the optuna optimizer')
    parser.add_argument('--testing-model', action='store_true', default=False, help='run testing PPO')
    parser.add_argument('--optuna-conf', type=str, default=None, help='optuna configuration (JSON file)')
    parser.add_argument('--optuna-processes', type=int, default=None, help='number of parallel processes')
    parser.add_argument('--optuna-trials', type=int, default=DEFAULT_OPTUNA_TRIALS, help='number of trials')
    parser.add_argument('--net-size', type=str, default="tiny", help='network architecture')
    parser.add_argument('--config', type=str, default=None, help='JSON config file')
    parser.add_argument('--save-interval', type=int, default=None)
    args = parser.parse_args(remaining_args)
    args_as_dict = map_generator.namespace_to_dict(args)
    args_as_dict.update(vars(map_config_as_dict))
    res = args_as_dict

    if args.config is not None:
        IGNORED_CONFIG_KEYS = ["optuna", "dir_prefix", "testing_model", "config"]
        with open(args.config, 'r') as f:
            config_args = json.load(f)
        default_args = vars(args)
        for key, value in config_args.items():
            if key in default_args and key not in IGNORED_CONFIG_KEYS:
                default_args[key] = value

        # Update the parser's default values
        for key, value in default_args.items():
            parser.set_defaults(**{key: value})

        args = parser.parse_args(remaining_args)
        print(args)
        res = vars(args)
    return res


if False:
    map_config_as_dict, map_config, remaining_args = map_generator.get_map_from_args_with_prob_dist()
    args = parse_args(remaining_args)
    args_dict = map_generator.namespace_to_dict(args)
    args_dict.update(map_config_as_dict)
    all_args = map_generator.dict_to_namespace(args_dict)


def test_grid_env():
    config_dict = parse_args([])
    config = SimpleNamespace(**config_dict)
    world = GridWorld(config)

    np.random.seed(2)
    env = DroneWorldEnv(config)
    print(env.reset(seed=1))
    print(env.step(0))
    print(env.step(1))
    print(env.step(2))
    print(env.step(3))
    env.close_log()


def train_with_ppo(config):
    np.random.seed(config.seed)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    dir_name = get_dir_name_from_config(config)

    if not os.path.exists(dir_name):
        os.mkdir(dir_name)

    world = GridWorld(config)
    if not config.optuna:
        world.plot_and_save_prob_dist(dir_name)

    with open(dir_name + "/config.json", "w") as f:
        json.dump(vars(config), f)

    def make_drone_env():
        env = DroneWorldEnv(config=config)
        return env

    policy_kwargs = dict(net_arch=[dict(pi=[64, 64], vf=[64, 64])])

    env = DummyVecEnv([make_drone_env])

    model = PPO("MlpPolicy", env,
                gamma=config.gamma,
                clip_range=config.clip_range,
                learning_rate=config.learning_rate,
                ent_coef=config.ent_coef,
                policy_kwargs=policy_kwargs)

    # Record training start time
    training_start_time = time.time()
    episodes_per_second_callback = EpisodesPerSecondCallback(model, config, dir_name, check_freq=10000)
    model.learn(total_timesteps=config.number_training_steps,
                callback=episodes_per_second_callback)
    # Record training end time
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    print(f"Total training time: {total_training_time:.2f} seconds")

    for one_env in env.envs:
        one_env.close_log()

    model_save_path = os.path.join(dir_name, "best_model")
    save_to_zip_file(model_save_path, params=model.get_parameters())
    full_model_save_path = os.path.join(dir_name, "full_best_model")
    model.save(full_model_save_path)
    print(f"Model saved at {full_model_save_path}")


def get_dir_name_from_config(config):
    r = config.dir_prefix
    if config.random_initial_position is True:
        r += "res-prob-random"
    else:
        r += "res-prob"
    r += f"-{config.world_x_size}x{config.world_y_size}"
    if config