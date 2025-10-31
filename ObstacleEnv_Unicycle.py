import gymnasium as gym
import numpy as np
from gymnasium import spaces
from shapely.geometry import Point, LineString
import matplotlib.pyplot as plt
plt.ion()

class ObstacleEnv_Unicycle(gym.Env):
    """
    连续控制避障环境（Unicycle 模型）
    动作 = [a_v, a_w] ∈ [-1, 1]²
        a_v 映射到 v ∈ [0, vmax]   线速度
        a_w 映射到 ω ∈ [-ω_max, ω_max]  角速度
    观测 = [x, y, cos(θ), sin(θ), dx, dy, dist, cos(angle_diff), sin(angle_diff), 
            obstacle_blocking, v/v_max, w/w_max] (12维)
    目标 = 最短路径到达目标点，强调靠近目标
    """

    def __init__(self, map_obstacles, start=(0, 0), goal=(300, 300)):
        super().__init__()
        self.map_obstacles = map_obstacles
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)

        # === 动作空间 ===
        self.v_max = 80
        self.w_max = np.pi / 6  # 最大角速度60°
        # 对称动作空间：a_v, a_w ∈ [-1, 1]
        # 在 step 中将 a_v 线性映射到 [0, v_max]，a_w 映射到 [-w_max, w_max]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # === 观测空间 ===
        # 扩展并归一化观测：
        # [x/800, y/800, cos(theta), sin(theta), (goal_x-x)/800, (goal_y-y)/800,
        #  dist/diag, cos(angle_diff), sin(angle_diff), obstacle_blocking,
        #  v/v_max, w/w_max]
        # obstacle_blocking: 1.0 表示视线被阻挡，0.0 表示无障碍物阻挡
        # v/v_max: 归一化线速度 [0, 1]
        # w/w_max: 归一化角速度 [-1, 1]
        self.map_size = 800.0
        self.map_diag = np.hypot(self.map_size, self.map_size)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, -1.0, -1.0, -1.0, 0.0, -1.0, -1.0, 0.0, 0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0,  1.0,  1.0,  1.0,  1.0, 1.0,  1.0,  1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # 存储当前速度用于观测
        self.v_current = 0.0
        self.w_current = 0.0

        self.dt = 1.0
        self.max_steps = 3000
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x, self.y = self.start.copy()
        self.theta = np.random.uniform(-np.pi, np.pi)
        self.step_count = 0
        self.path = [(self.x, self.y)]
        self.prev_dist = np.hypot(self.goal[0]-self.x, self.goal[1]-self.y)
        # 初始化速度
        self.v_current = 0.0
        self.w_current = 0.0
        # 检测视线是否被阻挡
        self.obstacle_blocking = self._check_line_of_sight()
        return self._get_obs(), {}

    def _check_line_of_sight(self):
        """
        检测从小车当前位置到目标点的视线是否被障碍物阻挡
        返回 True 如果有障碍物阻挡，False 如果没有
        """
        # 创建从小车位置到目标点的线段
        line = LineString([(self.x, self.y), (self.goal[0], self.goal[1])])
        
        # 检查线段是否与任何障碍物相交
        for obstacle in self.map_obstacles:
            if line.intersects(obstacle):
                return True
        return False

    def _get_obs(self):
        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y
        dist = np.hypot(dx, dy)
        goal_angle = np.arctan2(dy, dx)
        # 统一使用绝对值，与step()中的计算保持一致
        angle_diff = abs(np.arctan2(np.sin(goal_angle - self.theta), np.cos(goal_angle - self.theta)))

        x_norm = np.clip(self.x / self.map_size, 0.0, 1.0)
        y_norm = np.clip(self.y / self.map_size, 0.0, 1.0)
        dx_norm = np.clip(dx / self.map_size, -1.0, 1.0)
        dy_norm = np.clip(dy / self.map_size, -1.0, 1.0)
        dist_norm = np.clip(dist / self.map_diag, 0.0, 1.0)

        # 障碍物阻挡标志：1.0 表示被阻挡，0.0 表示无障碍物阻挡
        blocking_flag = 1.0 if self.obstacle_blocking else 0.0
        
        # 归一化速度信息
        v_norm = np.clip(self.v_current / self.v_max, 0.0, 1.0)
        w_norm = np.clip(self.w_current / self.w_max, -1.0, 1.0)
        
        return np.array([
            x_norm,
            y_norm,
            np.cos(self.theta),
            np.sin(self.theta),
            dx_norm,
            dy_norm,
            dist_norm,
            np.cos(angle_diff),
            np.sin(angle_diff),
            blocking_flag,
            v_norm,
            w_norm
        ], dtype=np.float32)

    def step(self, action):
        self.step_count += 1
        a_v = np.clip(action[0], -1.0, 1.0)
        a_w = np.clip(action[1], -1.0, 1.0)
        # 将 a_v ∈ [-1,1] 线性映射到 [0, v_max]
        v = ((a_v + 1.0) * 0.5) * self.v_max
        w = a_w * self.w_max

        # --- 保存更新前的位置，用于检测边界碰撞和实际移动距离 ---
        prev_x = self.x
        prev_y = self.y

        # --- Unicycle dynamics ---
        self.x += v * np.cos(self.theta) * self.dt
        self.y += v * np.sin(self.theta) * self.dt
        self.theta += w * self.dt

        # --- 边界碰撞检测（在clip之前） ---
        boundary_collision_x = False
        boundary_collision_y = False
        if self.x < 0 or self.x > 800:
            boundary_collision_x = True
        if self.y < 0 or self.y > 800:
            boundary_collision_y = True

        # --- 边界限制（clip） ---
        self.x = np.clip(self.x, 0, 800)
        self.y = np.clip(self.y, 0, 800)
        self.theta = np.arctan2(np.sin(self.theta), np.cos(self.theta))
        
        # --- 计算实际移动距离（考虑边界clip） ---
        actual_forward_dist = np.hypot(self.x - prev_x, self.y - prev_y)
        
        # --- 保存当前速度用于观测（考虑实际移动） ---
        # 如果被边界clip，实际速度应该基于实际移动距离
        if actual_forward_dist > 0:
            # 实际移动距离除以时间，得到有效速度
            effective_v = actual_forward_dist / self.dt
            self.v_current = effective_v
        else:
            # 没有实际移动，速度设为0（避免速度奖励与前进距离矛盾）
            self.v_current = 0.0
        self.w_current = w

        # --- 计算距离与方向 ---
        p = Point(self.x, self.y)
        collision = any(p.within(poly) for poly in self.map_obstacles)
        dist = np.hypot(self.goal[0]-self.x, self.goal[1]-self.y)
        goal_angle = np.arctan2(self.goal[1]-self.y, self.goal[0]-self.x)
        angle_diff = abs(np.arctan2(np.sin(goal_angle - self.theta), np.cos(goal_angle - self.theta)))

        # --- 检测视线是否被障碍物阻挡 ---
        self.obstacle_blocking = self._check_line_of_sight()

        dist_improve = self.prev_dist - dist
        self.prev_dist = dist
        self.path.append((self.x, self.y))

        # === 奖励函数 ===
        # 核心目标：靠近目标（优先级最高）
        # 1. 距离改善奖励：鼓励靠近目标（这是最重要的目标）
        reward = 5.0 * dist_improve  # 增加权重，强调靠近目标
        
        # 2. 朝向目标奖励：鼓励面向目标方向（平滑奖励，减少方差）
        reward += 2.0 * np.cos(angle_diff)
        
        # 3. 边界碰撞惩罚（优先处理边界问题）
        boundary_collision = boundary_collision_x or boundary_collision_y
        if boundary_collision:
            # 边界碰撞：给予惩罚，避免小车卡在边界
            reward -= 20.0  # 边界碰撞惩罚
        
        # 4. 速度相关奖励（次要目标，权重降低，避免与避障冲突）
        # 使用实际有效速度（考虑边界clip），避免速度奖励与实际移动矛盾
        effective_v = self.v_current  # 使用基于实际移动距离的有效速度
        min_speed_threshold = 0.15 * self.v_max  # 降低最小速度阈值（15%的最大速度）
        if not self.obstacle_blocking:
            # 视线无阻挡：鼓励朝向目标前进
            if effective_v < min_speed_threshold:
                # 速度过低时轻微惩罚（避免原地转圈，但惩罚较小）
                speed_penalty = 1.0 * (1.0 - effective_v / min_speed_threshold)
                reward -= speed_penalty
            else:
                # 速度足够且朝向目标：给予奖励（权重降低）
                # 奖励与朝向目标的角度相关，强调有效前进
                speed_bonus = 1.5 * (effective_v / self.v_max) * np.cos(angle_diff)
                reward += speed_bonus
        else:
            # 视线被阻挡：降低速度要求，优先避障
            # 不强制速度，避免碰撞风险
            if effective_v < min_speed_threshold * 0.5:
                # 只在极低速度时轻微惩罚
                speed_penalty = 0.5 * (1.0 - effective_v / (min_speed_threshold * 0.5))
                reward -= speed_penalty
        
        # 5. 视线阻挡处理
        if self.obstacle_blocking:
            # 视线被阻挡：轻微惩罚，引导策略考虑绕行
            reward -= 2.0  # 降低惩罚，避免过度影响
        

        done = False
        truncated = False
        if collision:
            # 强化碰撞惩罚：明确不能与物体发生碰撞
            reward -= 800  # 大幅增加碰撞惩罚，让策略明确避免碰撞
            done = True
        elif dist < 20.0:
            # 到达目标：给予大奖励（不包含时间相关奖励）
            reward += 1000
            done = True
        elif self.step_count >= self.max_steps:
            # 达到上限：根据最终距离给惩罚（平滑）
            final_penalty = 2.0 * (dist / 100.0)  # 归一化惩罚
            reward -= final_penalty
            truncated = True

        return self._get_obs(), reward, done, truncated, {
            "collision": collision,
            "boundary_collision": boundary_collision,
            "distance": dist,
            "step": self.step_count,
            "obstacle_blocking": self.obstacle_blocking,
            "actual_forward_dist": actual_forward_dist
        }

    def render(self, mode='human'):
        plt.figure(1)
        plt.clf()
        for poly in self.map_obstacles:
            x, y = poly.exterior.xy
            plt.fill(x, y, alpha=0.6, fc='gray', ec='black')

        path = np.array(self.path)
        plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2)
        plt.scatter([self.start[0]], [self.start[1]], c='green', s=100, label='Start')
        plt.scatter([self.goal[0]], [self.goal[1]], c='red', s=100, label='Goal')
        plt.scatter([self.x], [self.y], c='blue', s=50, label='Current')

        arrow_len = 20
        plt.arrow(self.x, self.y,
                  arrow_len*np.cos(self.theta), arrow_len*np.sin(self.theta),
                  head_width=10, fc='blue', ec='blue')

        plt.xlim(0, 800)
        plt.ylim(0, 800)
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper right')
        plt.title(f'Step: {self.step_count}')
        plt.pause(0.001)

    def close(self):
        plt.close()
