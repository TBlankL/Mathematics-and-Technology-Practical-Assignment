import numpy as np
import matplotlib.pyplot as plt
from map_obstacles import make_obstacles
from ObstacleEnv_Unicycle import ObstacleEnv_Unicycle
from stable_baselines3 import DDPG
import os
from matplotlib.cm import get_cmap

# 彩色障碍绘制
COLORMAP = get_cmap('tab20')  # 可选 'tab10','tab20','Set3'等

def plot_obstacles_colored(ax, obstacles):
    for idx, poly in enumerate(obstacles):
        xs, ys = poly.exterior.xy
        color = COLORMAP(idx % COLORMAP.N)
        ax.fill(xs, ys, alpha=0.7, color=color, label=f'Obstacle {idx+1}' if idx==0 else None, linewidth=0.7, edgecolor='black')

# 轨迹绘制（兼容你之前函数签名）
def plot_trajectory_and_obstacles(path, obstacles, save_path='trajectory_with_obstacles.png'):
    fig, ax = plt.subplots(figsize=(8,8))
    plot_obstacles_colored(ax, obstacles)
    path = np.array(path)
    ax.plot(path[:,0], path[:,1], 'b-', lw=2, label='Trajectory')
    ax.scatter([path[0,0]], [path[0,1]], c='green', s=100, label='Start')
    ax.scatter([path[-1,0]], [path[-1,1]], c='red', s=100, label='End')
    ax.set_xlim(0,800)
    ax.set_ylim(0,800)
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Unicycle RL Path in Colored Obstacle Field')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"图像已保存为 {save_path}!")
    plt.show()

def plot_multiple_trajectories_and_obstacles(paths, obstacles, save_path='trajectories_with_obstacles.png'):
    fig, ax = plt.subplots(figsize=(8,8))
    plot_obstacles_colored(ax, obstacles)
    for idx, p in enumerate(paths):
        p = np.array(p)
        color = COLORMAP(idx % COLORMAP.N)
        ax.plot(p[:,0], p[:,1], '-', lw=2, color=color, label=f'Trajectory {idx+1}')
        ax.scatter([p[0,0]], [p[0,1]], c=[color], s=60)
        ax.scatter([p[-1,0]], [p[-1,1]], c=[color], s=60, marker='x')
    ax.set_xlim(0,800)
    ax.set_ylim(0,800)
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Unicycle RL Paths in Colored Obstacle Field')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=11, ncol=1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"图像已保存为 {save_path}!")
    plt.show()

def run_policy_and_plot(model_path, checkpoint_steps=100000, save_img_path='rl_path_with_obstacles.png'):
    # 1. 构建障碍物
    obstacles = make_obstacles(buffer_dist=10.0)
    env = ObstacleEnv_Unicycle(map_obstacles=obstacles)
    # 2. 加载 RL 模型
    model = DDPG.load(model_path)
    obs, _ = env.reset()
    trajectory = [env.start.tolist()]
    for step in range(env.max_steps):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        trajectory.append([env.x, env.y])
        if done or truncated:
            break
    # 3. 绘制
    plot_trajectory_and_obstacles(trajectory, obstacles, save_path=save_img_path)

def run_policy_and_plot_multiple(model_path, num_episodes=5, save_img_path='rl_paths_with_obstacles.png'):
    # 1. 构建障碍物（复用同一套障碍）
    obstacles = make_obstacles(buffer_dist=10.0)
    # 2. 加载 RL 模型
    model = DDPG.load(model_path)
    # 3. 多次 rollout 收集轨迹
    paths = []
    for _ in range(num_episodes):
        env = ObstacleEnv_Unicycle(map_obstacles=obstacles)
        obs, _ = env.reset()
        traj = [env.start.tolist()]
        for step in range(env.max_steps):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            traj.append([env.x, env.y])
            if done or truncated:
                break
        paths.append(traj)
    # 4. 绘制多条轨迹
    plot_multiple_trajectories_and_obstacles(paths, obstacles, save_path=save_img_path)

if __name__ == "__main__":
    # 用 RL policy 跑一条轨迹直接画
    # 修改模型名路径如下。优先用 step 多的 checkpoint，隔离输出文件名以免覆盖
    ckpt_path = os.path.abspath("ddpg_best/best_model.zip")
    # 单条轨迹
    # run_policy_and_plot(ckpt_path, save_img_path='rl_policy_path_colored.png')
    # 多条轨迹
    run_policy_and_plot_multiple(ckpt_path, num_episodes=5, save_img_path='rl_policy_paths_colored.png')