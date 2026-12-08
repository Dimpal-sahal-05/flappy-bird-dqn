# Flappy Bird DQN Agent
 
 This project trains a Deep Q-Network (DQN) agent to play Flappy Bird from scratch. The agent learns only from rewards, using experience replay, a target network, Huber loss and gradient clipping. It is built with PyTorch and Gymnasium, with configurable hyperparameters in YAML and automatic saving of the best model.

## Project Structure
 
```
.
├── agent.py               # Training and testing loop (main script)
├── dqn.py                 # Neural network (Q-network)
├── experience_replay.py   # Replay memory (FIFO buffer)
├── parameters.yaml        # Hyperparameters
└── runs/                  # Saved models and logs (created automatically)
```
 
## How It Works
 
- **Environment:** `FlappyBird-v0` with `use_lidar=False`, which gives a 12-value observation and 2 actions (do nothing / flap).
- **Network:** a small MLP, `12 -> 256 -> 2`, that outputs a Q-value for each action.
- **Exploration:** epsilon-greedy, with epsilon decaying per episode.
- **Replay memory:** transitions are stored in a FIFO buffer and sampled in random mini-batches.
- **Target network:** a separate copy of the network, synced with the policy network every `network_sync_rate` steps, for stable targets.
- **Learning:** one gradient update on every environment step, using SmoothL1 (Huber) loss, Adam and gradient clipping.
- **Checkpointing:** the best model is saved when the average reward over the last 50 episodes improves (not on a single lucky episode).
 
## Requirements
 
- Python 3.9+
- PyTorch
- gymnasium
- flappy-bird-gymnasium
- PyYAML
 
```bash
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```
 
The script picks the best available device automatically (Apple MPS, then CUDA, then CPU).
 
## Hyperparameters
 
Defined in `parameters.yaml`:
 
```yaml
flappybirdv0:
  env_id: FlappyBird-v0
  epsilon_init: 1
  epsilon_min: 0.01
  epsilon_decay: 0.9995
  replay_memory_size: 100000
  mini_batch_size: 64
  network_sync_rate: 1000
  alpha: 0.0005
  gamma: 0.99
  reward_threshold: 1000
```
 
  
| Parameter | Meaning |
|---|---|
| `epsilon_init` / `epsilon_min` | Starting and minimum exploration rate |
| `epsilon_decay` | Multiplied into epsilon after each episode |
| `replay_memory_size` | Max number of stored transitions |
| `mini_batch_size` | Transitions sampled per gradient update |
| `network_sync_rate` | Steps between target network updates |
| `alpha` | Learning rate |
| `gamma` | Discount factor |
| `reward_threshold` | Episode ends once this reward is reached |
 
With `epsilon_decay: 0.9995`, epsilon reaches its minimum at around episode 900.
 
## Usage
 
### Train
 
```bash
python agent.py flappybirdv0 --train
```
 
Progress prints every 20 episodes:
 
```
episode=500 reward=12.3 avg50=8.7 epsilon=0.0816
```
 
Train for at least 20,000 - 1,00,000 episodes, and keep going while `avg50` is still rising. Stop with `Ctrl+C`.
 
### Test
 
```bash
python agent.py flappybirdv0
```
 
This loads the saved model and runs it with rendering and no exploration (epsilon = 0).
 
## Output Files
 
Saved in `runs/`:
 
| File | Description |
|---|---|
| `flappybirdv0.pt` | Best model (highest 50-episode average reward) |
| `flappybirdv0_latest.pt` | Periodic checkpoint, saved every 500 episodes |
| `flappybirdv0.log` | Log of each new best average |
 
## Tips
 
- If you change the environment settings (such as `use_lidar`) or the network size, delete the old `.pt` files and retrain. Old models will not load or will behave wrongly.
- For evaluating a model, 100-300 test episodes is enough. Check the average and minimum reward, not just one run.
- For long test runs, turn off rendering (`render=False`) so it runs much faster.
- If `avg50` stays flat near 0 after a few thousand episodes, check the epsilon decay and that learning happens inside the step loop.