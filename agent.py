import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random
from collections import deque
 
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
 
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)
 
 
class Agent:
    def __init__(self, param_set):
        self.param_set = param_set
 
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]
 
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
 
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
 
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
 
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
 
        # FIX: SmoothL1 (Huber) loss is more stable than MSE for DQN
        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = None
 
        # checkpointing settings
        self.avg_window = 50           # episodes used for the moving average
        self.min_episodes_to_save = 100  # don't save "best" before this many episodes
        self.print_every = 20          # print every N episodes
        self.periodic_save_every = 500   # also keep a periodic checkpoint
 
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")
        self.LATEST_FILE = os.path.join(RUNS_DIR, f"{self.param_set}_latest.pt")
 
    def run(self, is_training=True, render=False):
 
        # FIX: use_lidar=False gives the 12-dim observation and is much easier to learn.
        # Same call is used for train and test, so shapes always match.
        env = gym.make(
            "FlappyBird-v0",
            render_mode="human" if render else None,
            use_lidar=False,
        )
 
        num_states = env.observation_space.shape[0]  # input dim
        num_actions = env.action_space.n  # output dim
 
        policy_dqn = DQN(num_states, num_actions).to(device)
 
        # FIX: epsilon always defined (was a NameError in test mode)
        epsilon = self.epsilon_init if is_training else 0.0
 
        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
 
            target_dqn = DQN(num_states, num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
 
            steps = 0
 
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
 
            recent_rewards = deque(maxlen=self.avg_window)
            best_avg_reward = float("-inf")
 
        else:
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()
 
        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)
 
            episode_reward = 0
            terminated = False
            truncated = False
 
            while (not terminated and not truncated
                   and episode_reward < self.reward_threshold):
 
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()  # explore
                    action = torch.tensor(action, dtype=torch.long, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()  # exploit
 
                next_state, reward, terminated, truncated, _ = env.step(action.item())
 
                episode_reward += reward
 
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)
 
                if is_training:
                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1
 
                    # FIX: learn EVERY step (was once per episode)
                    if len(memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)
 
                        # sync target network
                        if steps >= self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            steps = 0
 
                state = next_state
 
            if is_training:
                # epsilon decay (per episode)
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
 
                recent_rewards.append(episode_reward)
                avg_reward = sum(recent_rewards) / len(recent_rewards)
 
                if (episode + 1) % self.print_every == 0:
                    print(f"episode={episode+1} reward={episode_reward:.1f} "
                          f"avg{self.avg_window}={avg_reward:.1f} epsilon={epsilon:.4f}")
 
                # FIX: save on best MOVING AVERAGE, not a single lucky episode
                if (episode + 1 >= self.min_episodes_to_save
                        and len(recent_rewards) == self.avg_window
                        and avg_reward > best_avg_reward):
                    best_avg_reward = avg_reward
                    log_msg = (f"best avg reward = {avg_reward:.2f} "
                               f"at episode={episode+1} (epsilon={epsilon:.4f})")
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")
                    print(log_msg)
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
 
                # periodic checkpoint
                if (episode + 1) % self.periodic_save_every == 0:
                    torch.save(policy_dqn.state_dict(), self.LATEST_FILE)
            else:
                print(f"test episode={episode+1} total reward={episode_reward:.1f}")
 
            # env.close() - manually stop
 
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states, rewards, terminations = zip(*mini_batch)
 
        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)
 
        # target Q-values (zero future value if terminated)
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]
 
        # current Q-values for the actions taken
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)
 
        loss = self.loss_fn(current_q, target_q)
 
        self.optimizer.zero_grad()
        loss.backward()
        # FIX: gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), 10)
        self.optimizer.step()
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument("hyperparameters", help="name of the set in parameters.yaml")
    parser.add_argument("--train", help="Training mode", action="store_true")
    args = parser.parse_args()
 
    dql = Agent(param_set=args.hyperparameters)
 
    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)
 