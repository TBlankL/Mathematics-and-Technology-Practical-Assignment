# Unicycle Obstacle Avoidance with DDPG

A reinforcement learning project that trains a unicycle robot to navigate through a complex obstacle field using Deep Deterministic Policy Gradient (DDPG) algorithm. The agent learns to reach the goal while avoiding collisions with 12 different obstacles.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Visualization](#visualization)
- [Model Evaluation](#model-evaluation)
- [Configuration](#configuration)
- [File Descriptions](#file-descriptions)

## ✨ Features

- **DDPG Reinforcement Learning**: Uses Stable-Baselines3 DDPG implementation for continuous control
- **Unicycle Dynamics**: Realistic unicycle robot model with continuous velocity and angular velocity control
- **Complex Obstacle Field**: 12 different obstacles (squares, circles, triangles, parallelograms, rectangles) in an 800x800 map
- **Detailed Evaluation Metrics**: Tracks success rate, collision rate, average distance, and episode statistics
- **Checkpoint System**: Automatic model saving at regular intervals
- **Training Visualization**: Comprehensive TensorBoard logging and plotting tools
- **Trajectory Visualization**: Color-coded obstacle visualization with trajectory plotting

## 📁 Project Structure

```
.
├── Code/
│   ├── train_ddpg_unicycle.py      # Main training script
│   ├── ObstacleEnv_Unicycle.py     # Gymnasium environment for unicycle robot
│   ├── map_obstacles.py            # Obstacle map generation
│   ├── plot_the_picture.py         # Trajectory visualization
│   ├── visualize_training.py       # Training metrics visualization
│   └── training_plots/             # Generated training plots
├── ddpg_best/                      # Best model checkpoints
│   ├── best_model_best.zip         # Best performing model
│   └── detailed_eval_results.json  # Detailed evaluation metrics
├── ddpg_checkpoints/               # Regular training checkpoints
├── ddpg_eval/                      # Evaluation logs
└── ddpg_unicycle_tb/               # TensorBoard logs
```

## 📦 Dependencies

This project requires the following Python packages:

- `stable-baselines3` - DDPG implementation and RL utilities
- `gymnasium` - Reinforcement learning environment interface
- `shapely` - Geometric operations for obstacle detection
- `numpy` - Numerical computations
- `matplotlib` - Plotting and visualization
- `tensorboard` - Training metrics logging

## 🔧 Installation

1. Clone or download this repository

2. Install required packages:

```bash
pip install stable-baselines3 gymnasium shapely numpy matplotlib tensorboard
```

Or create a requirements.txt and install:

```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Training a New Model

To train a new DDPG model from scratch:

```bash
cd Code
python train_ddpg_unicycle.py
```

The training script will:

- Create an obstacle environment with 12 obstacles
- Initialize a DDPG agent (or load existing model if found)
- Train for 200,000 timesteps (configurable)
- Save checkpoints every 100,000 steps
- Evaluate and save best model based on success rate
- Log training metrics to TensorBoard

### Resuming Training

The script automatically attempts to load an existing model from `ddpg_best/best_model.zip`. If found, training continues from that checkpoint.

### Key Training Parameters

You can modify these in `train_ddpg_unicycle.py`:

- `TIMESTEPS`: Total training steps (default: 200,000)
- `eval_freq`: Evaluation frequency (default: 10,000 steps)
- `n_eval_episodes`: Number of episodes per evaluation (default: 20)
- Learning rate: 1e-4
- Buffer size: 200,000
- Batch size: 256

## 📊 Visualization

### View Training Metrics in TensorBoard

```bash
tensorboard --logdir=ddpg_unicycle_tb
```

Then open `http://localhost:6006` in your browser.

### Generate Training Plots

Generate comprehensive training visualization plots:

```bash
cd Code
python visualize_training.py
```

This creates plots in `Code/training_plots/` showing:

- Training reward over time
- Episode length
- Learning rate
- Loss functions
- Q-values
- Evaluation vs training rewards

### Visualize Trajectories

Plot robot trajectories with the trained model:

**Single trajectory:**

```python
from plot_the_picture import run_policy_and_plot
run_policy_and_plot('ddpg_best/best_model.zip', save_img_path='trajectory.png')
```

**Multiple trajectories:**

```python
from plot_the_picture import run_policy_and_plot_multiple
run_policy_and_plot_multiple('ddpg_best/best_model.zip', num_episodes=5, save_img_path='trajectories.png')
```

Or run directly:

```bash
cd Code
python plot_the_picture.py
```

## 🎯 Model Evaluation

The training script uses a custom evaluation callback that tracks:

- **Success Rate**: Percentage of episodes reaching within 20 units of the goal
- **Collision Rate**: Percentage of episodes with collisions
- **Mean Distance**: Average final distance to goal
- **Mean Steps**: Average episode length
- **Mean Reward**: Average episode reward

Evaluation results are saved in `ddpg_best/detailed_eval_results.json` and printed during training.

## ⚙️ Configuration

### Environment Configuration

The `ObstacleEnv_Unicycle` environment parameters (in `ObstacleEnv_Unicycle.py`):

- Map size: 800x800
- Start position: (0, 0)
- Goal position: (300, 300)
- Max velocity: 80 units/step
- Max angular velocity: π/6 rad/step (30°/step)
- Max steps per episode: 3,000
- Obstacle buffer distance: 10.0 units

### Reward Function

The reward function prioritizes:

1. **Distance improvement** (weight: 5.0) - Primary objective
2. **Orientation to goal** (weight: 2.0) - Smooth navigation
3. **Velocity maintenance** (weight: 1.5) - Efficient movement
4. **Collision avoidance** (penalty: -800) - Critical constraint
5. **Boundary collisions** (penalty: -20) - Boundary awareness
6. **Goal reaching** (bonus: +1000) - Success reward

## 📄 File Descriptions

### Core Files

- **`train_ddpg_unicycle.py`**: Main training script with DDPG agent setup, callbacks, and training loop
- **`ObstacleEnv_Unicycle.py`**: Gymnasium environment implementing unicycle dynamics, obstacle collision detection, and reward calculation
- **`map_obstacles.py`**: Generates 12 obstacles with buffer zones for collision detection
- **`plot_the_picture.py`**: Loads trained models and visualizes trajectories through the obstacle field
- **`visualize_training.py`**: Parses TensorBoard logs and generates training metric visualizations

### Key Classes and Functions

- **`ObstacleEnv_Unicycle`**: Custom Gymnasium environment for unicycle navigation
- **`DetailedEvalCallback`**: Custom callback tracking multiple performance metrics
- **`make_obstacles()`**: Creates obstacle polygons with buffer zones

## 📈 Training Process

1. **Initialization**: Creates environment with 12 obstacles and initializes DDPG agent
2. **Training Loop**: Agent interacts with environment, collecting experiences
3. **Periodic Evaluation**: Every 10,000 steps, evaluates performance on 20 episodes
4. **Checkpoint Saving**: Saves model every 100,000 steps and best model based on success rate
5. **Metrics Logging**: Logs all metrics to TensorBoard for visualization

## 🎓 Learning Algorithm

**DDPG (Deep Deterministic Policy Gradient)**:

- Actor-critic architecture for continuous action spaces
- Ornstein-Uhlenbeck noise for exploration
- Experience replay buffer (200,000 transitions)
- Target network updates with soft updates (τ=0.005)
- Discount factor γ=0.99

## 📝 Notes

- The model learns to navigate from (0,0) to (300,300) through 12 obstacles
- Obstacles include various shapes: squares, circles, triangles, parallelograms, rectangles
- Each obstacle has a 10-unit buffer zone for safety margin
- The agent receives rich observations including position, orientation, goal direction, and obstacle blocking information

## 🔍 Troubleshooting

**Issue**: Import errors  
**Solution**: Ensure all dependencies are installed correctly

**Issue**: No TensorBoard logs  
**Solution**: Check that `ddpg_unicycle_tb/` directory exists and contains event files

**Issue**: Model not loading  
**Solution**: Verify the path in `train_ddpg_unicycle.py` matches your checkpoint location

## 📄 License

This project is part of a course assignment.

## 👤 Author

Student ID: 202230100295 (林峻涛)

