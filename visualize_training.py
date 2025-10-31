"""
从TensorBoard事件文件读取并可视化训练过程的所有指标
支持绘制以下图表：
1. 训练奖励（rollout/ep_rew_mean）
2. 训练回合长度（rollout/ep_len_mean）
3. 学习率（train/learning_rate）
4. Q值损失（train/loss）
5. 策略损失（train/policy_gradient_loss）
6. Q值（train/q_value）
7. 评估奖励（eval/mean_reward）
8. 其他所有TensorBoard记录的标量指标

依赖: tensorboard (pip install tensorboard)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import glob

# 导入TensorBoard EventAccumulator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_tensorboard_logs(tb_log_dir):
    """
    从TensorBoard日志目录加载所有事件文件
    
    Args:
        tb_log_dir: TensorBoard日志目录路径
        
    Returns:
        dict: {run_name: {metric_name: (steps, values)}}
    """
    all_logs = {}
    
    # 查找所有包含事件文件的子目录
    event_dirs = []
    for root, dirs, files in os.walk(tb_log_dir):
        if any(f.startswith('events.out.tfevents') for f in files):
            event_dirs.append(root)
    
    if not event_dirs:
        print(f"在 {tb_log_dir} 中未找到TensorBoard事件文件")
        return all_logs
    
    # 按目录名排序（假设是DDPG_1, DDPG_2等）
    event_dirs.sort(key=lambda x: int(os.path.basename(x).split('_')[-1]) if os.path.basename(x).split('_')[-1].isdigit() else 0)
    
    print(f"找到 {len(event_dirs)} 个训练运行:")
    for event_dir in event_dirs:
        run_name = os.path.basename(event_dir)
        print(f"  - {run_name}")
        
        try:
            # 创建EventAccumulator
            ea = EventAccumulator(event_dir)
            ea.Reload()
            
            # 获取所有标量标签
            scalar_tags = ea.Tags()['scalars']
            
            run_data = {}
            for tag in scalar_tags:
                scalar_events = ea.Scalars(tag)
                steps = [s.step for s in scalar_events]
                values = [s.value for s in scalar_events]
                run_data[tag] = (np.array(steps), np.array(values))
            
            if run_data:
                all_logs[run_name] = run_data
                print(f"    ✓ 加载了 {len(scalar_tags)} 个指标")
            else:
                print(f"    ✗ 未找到标量数据")
                
        except Exception as e:
            print(f"    ✗ 加载失败: {e}")
    
    return all_logs

def plot_training_reward(all_logs, save_dir='./training_plots'):
    """绘制训练奖励曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for run_name, run_data in all_logs.items():
        if 'rollout/ep_rew_mean' in run_data:
            steps, values = run_data['rollout/ep_rew_mean']
            ax.plot(steps, values, label=f'{run_name}', linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Episode Reward (Mean)', fontsize=12)
    ax.set_title('Training Reward Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, '01_training_reward.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 保存: {save_path}")
    plt.close()

def plot_episode_length(all_logs, save_dir='./training_plots'):
    """绘制回合长度曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for run_name, run_data in all_logs.items():
        if 'rollout/ep_len_mean' in run_data:
            steps, values = run_data['rollout/ep_len_mean']
            ax.plot(steps, values, label=f'{run_name}', linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Episode Length (Mean)', fontsize=12)
    ax.set_title('Episode Length Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, '02_episode_length.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 保存: {save_path}")
    plt.close()

def plot_learning_rate(all_logs, save_dir='./training_plots'):
    """绘制学习率曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for run_name, run_data in all_logs.items():
        if 'train/learning_rate' in run_data:
            steps, values = run_data['train/learning_rate']
            ax.plot(steps, values, label=f'{run_name}', linewidth=1.5, alpha=0.7)
    
    if ax.get_lines():
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Learning Rate', fontsize=12)
        ax.set_title('Learning Rate Over Time', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, '03_learning_rate.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 保存: {save_path}")
    else:
        print("⚠ 未找到学习率数据")
    plt.close()

def plot_losses(all_logs, save_dir='./training_plots'):
    """绘制所有损失函数"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 查找所有损失相关的指标
    loss_metrics = []
    for run_name, run_data in all_logs.items():
        for metric_name in run_data.keys():
            if 'loss' in metric_name.lower() and metric_name not in loss_metrics:
                loss_metrics.append(metric_name)
    
    if not loss_metrics:
        print("⚠ 未找到损失数据")
        return
    
    # 为每个损失创建单独的图
    for loss_metric in loss_metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for run_name, run_data in all_logs.items():
            if loss_metric in run_data:
                steps, values = run_data[loss_metric]
                ax.plot(steps, values, label=f'{run_name}', linewidth=1.5, alpha=0.7)
        
        metric_display = loss_metric.replace('train/', '').replace('_', ' ').title()
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(f'{metric_display} Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 使用安全的文件名
        safe_name = loss_metric.replace('/', '_').replace('\\', '_')
        save_path = os.path.join(save_dir, f'04_loss_{safe_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 保存: {save_path}")
        plt.close()

def plot_q_values(all_logs, save_dir='./training_plots'):
    """绘制Q值"""
    os.makedirs(save_dir, exist_ok=True)
    
    q_metrics = []
    for run_name, run_data in all_logs.items():
        for metric_name in run_data.keys():
            if 'q_value' in metric_name.lower() and metric_name not in q_metrics:
                q_metrics.append(metric_name)
    
    if not q_metrics:
        print("⚠ 未找到Q值数据")
        return
    
    for q_metric in q_metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for run_name, run_data in all_logs.items():
            if q_metric in run_data:
                steps, values = run_data[q_metric]
                ax.plot(steps, values, label=f'{run_name}', linewidth=1.5, alpha=0.7)
        
        metric_display = q_metric.replace('train/', '').replace('_', ' ').title()
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Q Value', fontsize=12)
        ax.set_title(f'{metric_display} Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        safe_name = q_metric.replace('/', '_').replace('\\', '_')
        save_path = os.path.join(save_dir, f'05_qvalue_{safe_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 保存: {save_path}")
        plt.close()

def plot_eval_rewards(all_logs, save_dir='./training_plots'):
    """绘制评估奖励"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    has_data = False
    for run_name, run_data in all_logs.items():
        if 'eval/mean_reward' in run_data:
            steps, values = run_data['eval/mean_reward']
            ax.plot(steps, values, label=f'{run_name} (Eval)', linewidth=1.5, alpha=0.7, marker='o', markersize=3)
            has_data = True
        
        # 同时绘制训练奖励作为对比
        if 'rollout/ep_rew_mean' in run_data:
            steps, values = run_data['rollout/ep_rew_mean']
            ax.plot(steps, values, label=f'{run_name} (Train)', linewidth=1.5, alpha=0.5, linestyle='--')
    
    if has_data:
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title('Training vs Evaluation Reward', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, '06_eval_reward.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 保存: {save_path}")
    else:
        print("⚠ 未找到评估奖励数据")
    plt.close()

def plot_comprehensive_overview(all_logs, save_dir='./training_plots'):
    """绘制综合概览图"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 使用最新的运行数据
    if not all_logs:
        return
    
    latest_run = sorted(all_logs.keys(), 
                       key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0)[-1]
    run_data = all_logs[latest_run]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 训练奖励
    if 'rollout/ep_rew_mean' in run_data:
        steps, values = run_data['rollout/ep_rew_mean']
        axes[0, 0].plot(steps, values, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Training Steps', fontsize=11)
        axes[0, 0].set_ylabel('Episode Reward', fontsize=11)
        axes[0, 0].set_title('Training Reward', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
    
    # 回合长度
    if 'rollout/ep_len_mean' in run_data:
        steps, values = run_data['rollout/ep_len_mean']
        axes[0, 1].plot(steps, values, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Training Steps', fontsize=11)
        axes[0, 1].set_ylabel('Episode Length', fontsize=11)
        axes[0, 1].set_title('Episode Length', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 学习率
    if 'train/learning_rate' in run_data:
        steps, values = run_data['train/learning_rate']
        axes[1, 0].plot(steps, values, 'r-', linewidth=2)
        axes[1, 0].set_xlabel('Training Steps', fontsize=11)
        axes[1, 0].set_ylabel('Learning Rate', fontsize=11)
        axes[1, 0].set_title('Learning Rate', fontsize=12, fontweight='bold')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 损失（优先显示train/loss）
    loss_keys = [k for k in run_data.keys() if 'loss' in k.lower()]
    if loss_keys:
        steps, values = run_data[loss_keys[0]]
        axes[1, 1].plot(steps, values, 'm-', linewidth=2)
        axes[1, 1].set_xlabel('Training Steps', fontsize=11)
        axes[1, 1].set_ylabel('Loss', fontsize=11)
        axes[1, 1].set_title(f'Loss ({loss_keys[0]})', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Training Overview - {latest_run}', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, '00_comprehensive_overview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 保存: {save_path}")
    plt.close()

def main():
    """主函数：生成所有训练过程可视化图表（仅使用TensorBoard）"""
    print("=" * 60)
    print("DDPG训练过程可视化工具（基于TensorBoard）")
    print("=" * 60)
    
    # TensorBoard日志目录（从当前目录查找）
    tb_log_dir = "./ddpg_unicycle_tb"
    
    # 如果当前目录下没有，尝试从上一级目录查找
    if not os.path.exists(tb_log_dir):
        tb_log_dir = "ddpg_unicycle_tb/DDPG_12/events.out.tfevents.1761879945.uranus.3550258.0"
    
    # 加载TensorBoard日志
    print("\n[1/2] 加载TensorBoard日志...")
    all_logs = load_tensorboard_logs(tb_log_dir)
    
    if not all_logs:
        print("\n❌ 未能加载任何TensorBoard日志")
        print(f"   请检查路径: {tb_log_dir}")
        print("   确保该目录包含 events.out.tfevents.* 文件")
        return
    
    print(f"\n✅ 成功加载 {len(all_logs)} 个训练运行的数据")
    
    # 显示可用的指标
    print("\n可用的指标:")
    for run_name, run_data in all_logs.items():
        print(f"  {run_name}: {len(run_data)} 个指标")
        for metric in sorted(run_data.keys())[:5]:  # 只显示前5个
            print(f"    - {metric}")
        if len(run_data) > 5:
            print(f"    ... 还有 {len(run_data)-5} 个指标")
    
    # 生成所有图表
    print("\n[2/2] 生成训练过程可视化图表...")
    
    # 综合概览
    plot_comprehensive_overview(all_logs)
    
    # 各个指标的详细图表
    plot_training_reward(all_logs)
    plot_episode_length(all_logs)
    plot_learning_rate(all_logs)
    plot_losses(all_logs)
    plot_q_values(all_logs)
    plot_eval_rewards(all_logs)
    
    print("\n" + "=" * 60)
    print("✅ 所有图表已生成完成！")
    print(f"📁 保存目录: ./training_plots/")
    print("=" * 60)
    
    # 列出生成的文件
    save_dir = './training_plots'
    if os.path.exists(save_dir):
        files = sorted(glob.glob(os.path.join(save_dir, '*.png')))
        print(f"\n生成的文件 ({len(files)} 个):")
        for f in files:
            print(f"  ✓ {os.path.basename(f)}")

if __name__ == "__main__":
    main()

