import os
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
import json

from ObstacleEnv_Unicycle import ObstacleEnv_Unicycle
from map_obstacles import make_obstacles


# =============================
# 自定义评估回调：记录更多指标
# =============================
class DetailedEvalCallback(BaseCallback):
    """
    详细评估回调，记录多个性能指标：
    - 成功率（到达目标的比例）
    - 碰撞率
    - 平均距离
    - 平均步数
    - 平均奖励
    """
    def __init__(self, eval_env, eval_freq=10000, n_eval_episodes=10, 
                 best_model_save_path=None, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_model_save_path = best_model_save_path
        self.best_mean_reward = -np.inf
        self.best_success_rate = 0.0
        self.eval_results = []
        
    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # 执行评估
            results = self._evaluate()
            self.eval_results.append({
                'timestep': self.num_timesteps,
                **results
            })
            
            # 保存评估结果到JSON
            results_file = os.path.join(
                os.path.dirname(self.best_model_save_path) if self.best_model_save_path 
                else ".", "detailed_eval_results.json"
            )
            with open(results_file, 'w') as f:
                json.dump(self.eval_results, f, indent=2)
            
            # 判断是否保存最佳模型
            # 优先级：先看成功率，再看平均奖励
            save_best = False
            if results['success_rate'] > self.best_success_rate:
                self.best_success_rate = results['success_rate']
                save_best = True
                if self.verbose > 0:
                    print(f"🎯 新的最佳成功率: {self.best_success_rate:.2%}")
            elif (results['success_rate'] == self.best_success_rate and 
                  results['mean_reward'] > self.best_mean_reward):
                self.best_mean_reward = results['mean_reward']
                save_best = True
            
            if save_best and self.best_model_save_path:
                os.makedirs(os.path.dirname(self.best_model_save_path), exist_ok=True)
                self.model.save(self.best_model_save_path + "_best")
                if self.verbose > 0:
                    print(f"💾 已保存最佳模型到: {self.best_model_save_path}_best")
                    
            # 打印评估结果
            if self.verbose > 0:
                print(f"\n{'='*60}")
                print(f"评估结果 (Timestep: {self.num_timesteps})")
                print(f"{'='*60}")
                print(f"平均奖励:       {results['mean_reward']:.2f}")
                print(f"成功率:         {results['success_rate']:.2%}")
                print(f"碰撞率:         {results['collision_rate']:.2%}")
                print(f"平均距离:       {results['mean_distance']:.2f}")
                print(f"平均步数:       {results['mean_steps']:.1f}")
                print(f"{'='*60}\n")
                
        return True
    
    def _evaluate(self):
        """执行评估，返回详细指标"""
        obs, _ = self.eval_env.reset()
        episode_rewards = []
        episode_lengths = []
        successes = []
        collisions = []
        final_distances = []
        
        for _ in range(self.n_eval_episodes):
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = self.eval_env.step(action)
                episode_reward += reward
                episode_length += 1
                
                if done or truncated:
                    # 记录结果
                    successes.append(info.get('distance', float('inf')) < 20.0)
                    collisions.append(info.get('collision', False))
                    final_distances.append(info.get('distance', float('inf')))
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            obs, _ = self.eval_env.reset()
        
        # 计算统计指标
        mean_reward = np.mean(episode_rewards)
        success_rate = np.mean(successes) if successes else 0.0
        collision_rate = np.mean(collisions) if collisions else 0.0
        valid_distances = [d for d in final_distances if d < float('inf')]
        mean_distance = np.mean(valid_distances) if valid_distances else float('inf')
        mean_steps = np.mean(episode_lengths)
        
        return {
            'mean_reward': float(mean_reward),
            'std_reward': float(np.std(episode_rewards)),
            'success_rate': float(success_rate),
            'collision_rate': float(collision_rate),
            'mean_distance': float(mean_distance),
            'mean_steps': float(mean_steps)
        }


# =============================
obstacles = make_obstacles(buffer_dist=10.0)
env = ObstacleEnv_Unicycle(map_obstacles=obstacles)
env = Monitor(env)  # 记录训练日志

# 创建评估环境用于最佳模型保存（基于 ep_rew_mean）
eval_env = ObstacleEnv_Unicycle(map_obstacles=obstacles)
eval_env = Monitor(eval_env)

# =============================

n_actions = env.action_space.shape[-1]
# 提高 v 维度(索引0)的 OU 噪声到 0.2，保持 ω 维度为 0.1
ou_sigma = np.array([0.2, 0.1], dtype=float) if n_actions >= 2 else 0.2
action_noise = OrnsteinUhlenbeckActionNoise(
    mean=np.zeros(n_actions), 
    sigma=ou_sigma
)

# =============================
# 尝试加载已训练模型，否则新建模型
# =============================
try:
    model = DDPG.load("ddpg_best/best_model.zip", env=env)
    print("🔄 加载成功：继续训练 best_model.zip \n")
except (FileNotFoundError, ValueError):
    print("⚠️ 未检测到已训练模型，重新初始化模型\n")
    model = DDPG(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=200000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        action_noise=action_noise,
        verbose=1,
        tensorboard_log="./ddpg_unicycle_tb/"
    )
# =============================
# 4️⃣ 设置回调与模型保存
# =============================
checkpoint_callback = CheckpointCallback(
    save_freq=100000,
    save_path="./ddpg_checkpoints/",
    name_prefix="ddpg_unicycle"
)

# 评估回调选项：
# 选项1：使用标准EvalCallback（基于平均奖励）
# 选项2：使用详细评估回调（记录更多指标，基于成功率和奖励综合判断）
USE_DETAILED_EVAL = True  # 设置为 True 使用详细评估，False 使用标准评估

if USE_DETAILED_EVAL:
    # 详细评估回调：记录成功率、碰撞率等多个指标，优先按成功率保存最佳模型
    eval_callback = DetailedEvalCallback(
        eval_env,
        eval_freq=10000,
        n_eval_episodes=20,  # 增加评估episode数量，获得更准确的统计
        best_model_save_path="./ddpg_best/best_model",
        verbose=1
    )
else:
    # 标准评估回调：根据评估回合的平均回报（ep_rew_mean）保存最佳模型
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./ddpg_best/",
        log_path="./ddpg_eval/",
        eval_freq=10000,
        n_eval_episodes=10,
        deterministic=True,
        render=False
    )

# =============================
# 5️⃣ 开始训练
# =============================
TIMESTEPS = 200000
model.learn(total_timesteps=TIMESTEPS, log_interval=100, callback=[checkpoint_callback, eval_callback])

model.save("ddpg_unicycle_final")
print("✅ 模型训练完成并已保存！")

