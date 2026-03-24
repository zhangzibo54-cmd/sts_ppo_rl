#@title Collecting Data func
from unittest import result

import sts_module
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from STS_Network import STSConfig, STSNetwork

import torch
import torch.multiprocessing as mp
from functools import partial
import random
import torch.nn.functional as F
import glob
import re

from torch.utils.data import DataLoader, Dataset
from torch.distributions import Categorical
import torch.optim as optim
import os
import signal

MAX_STEP_PER_FLOOR = 100
def preprocess_obs_for_model(obs_dict, device):
    """
    将单步的 observation 字典转换为模型可接受的 Batch Tensor 格式。

    参数:
        obs_dict (dict): C++ 模拟器返回的状态字典 (通常无 batch 维度)
        device (torch.device): 目标设备 ('cpu' 或 'cuda')

    返回:
        dict: 带有 Batch 维度 (B=1) 且存放在对应 device 上的 Tensor 字典
    """
    batch_dict = {}

    for key, value in obs_dict.items():
        # 1. 确保它是 PyTorch 的 Tensor
        # torch.as_tensor 相比 torch.tensor 更高效，因为它会尽量和原 numpy 数组共享内存
        if not isinstance(value, torch.Tensor):
            t_val = torch.as_tensor(value)
        else:
            t_val = value

        # 2. 在最前面增加 Batch 维度
        # 例如：原来的 shape 是 [16] (手牌)，unsqueeze(0) 后变成 [1, 16]
        t_val = t_val.unsqueeze(0)

        # 3. 搬运到指定的 device 上
        # .to(device) 是一个安全操作，如果它已经在 device 上，什么都不会发生
        batch_dict[key] = t_val.to(device)

    return batch_dict

def step_by_idx(sim, idx):
    s_t = sim.get_observation_dict()
    victory_reward, done = sim.step_by_idx(idx)
    if done:
      return  victory_reward, True
    s_tp1 = sim.get_observation_dict() #正是这个地方导致我们把gc设置为空后还在访问它，导致崩溃
    reward = compute_reward(s_t, s_tp1)
    return reward, done

def compute_reward(s_t, s_tp1):
    s_t_hp = s_t["global"][3].item() # 当前HP
    s_tp1_hp = s_tp1["global"][3].item() # 下一步HP
    s_t_floor = s_t["global"][6].item() # 当前楼层
    s_tp1_floor = s_tp1["global"][6].item() # 下一步
    return (s_tp1_hp - s_t_hp)*0.01 + (s_tp1_floor - s_t_floor) * 0.01 # 以 HP 变化为主，楼层提升也有奖励但权重较小

def rl_worker_run(seed, model, device="cpu"):
    """
    让模型自己玩一局游戏，收集一局完整的轨迹数据
    """
    print("begin one game with seed: ", seed)
    sim = sts_module.RLSimulator()
    sim.reset(seed)
    local_trajectory = []

    # 确保模型在推理模式，且在 CPU 上运行（子进程通常用 CPU 推理更稳，或者分配到特定 GPU）
    model.eval()
    step = 0
    old_floor = 0
    while True:
        # 1. 获取当前状态字典
        obs_dict = sim.get_observation_dict()
        # print("当前楼层: ",obs_dict["global"][6])
        # print("当前状态: ",obs_dict["global"])
        # print("当前选择0： ",obs_dict["choices"][0])
        choice_count = obs_dict["mask_choices"].sum().item() # 当前合法的选项数量
        # 如果没有合法选项（比如游戏结束或者特殊卡死状态），强制跳出
        if choice_count <= 0:
            break

        # 2. 将数据转换为 Tensor，增加 Batch 维度 (B=1)
        # 注意：你需要自己写一个预处理函数，和你在 BC 训练里用的 Dataset 预处理一样
        batch_obs = preprocess_obs_for_model(obs_dict, device)

        # 3. 神经网络前向传播
        with torch.no_grad():
            # 假设你的网络现在除了输出 logits，还输出一个价值 value
            logits, value = model(batch_obs)
            logits = logits[0] # 去掉 Batch 维度，变成一维 [128]

            # 【核心操作：Mask 非法动作】
            # 把 choice_count 之后的选项的 logits 变成 -无穷大，这样 softmax 之后概率就是 0
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:choice_count] = False # 前面的是合法动作，mask为False
            logits = logits.masked_fill(mask, -float('inf'))

            # 4. 根据概率分布采样一个动作
            dist = Categorical(logits=logits)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx) # 记录选这个动作的概率对数（PPO需要）

        idx = action_idx.item()

        # 5. 在 C++ 模拟器中执行这个 idx！
        # print("Worker {}: 模型选择动作 idx={}，正在执行...".format(seed, idx))
        reward, done = step_by_idx(sim, idx)
        # print("Worker {}: 游戏结束: {}".format(seed, done))
        # print("reward: ", reward)
        # 6. 记录 RL 所需的五要素：状态、动作、奖励、价值、概率对数
        local_trajectory.append({
            "obs": obs_dict,           # 原始状态
            "action": idx,             # 实际执行的动作索引
            "reward": reward,          # 环境返回的即时奖励
            "value": value.item(),     # Critic 网络对当前局势的评分
            "log_prob": log_prob.item(), # Actor 给出动作的置信度
            "done": done               # 是否结束
        })

        if old_floor == obs_dict["global"][6].item():
          step += 1
        else:
          old_floor = obs_dict["global"][6].item()
          if old_floor%10 == 0:
            print(f"one guy with seed{seed} goes to the floor: {old_floor}")
          step = 0
        if step > MAX_STEP_PER_FLOOR:
            print("超过最大步数，退出循环。")
            break
        if done:
            print("游戏结束，退出循环。")
            break
        # print(f"Worker {seed}: 选择动作 idx={idx} (合法选项数量={choice_count})", flush=True)
    # 直接把内存里的列表返回给主进程，不再存入硬盘！
    return local_trajectory


#@title rl trainer

def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
def to_device(data, device):
    if isinstance(data, dict):
        return {k: v.to(device) for k, v in data.items()}
    return data.to(device)
class PpoDataset(Dataset):
    def __init__(self, obs, actions, log_probs, returns, advantages):
        self.obs = obs
        self.actions = actions
        self.log_probs = log_probs
        self.returns = returns
        self.advantages = advantages

    def __len__(self):
        # 返回数据集的大小（通常是 batch_obs 的长度）
        return len(self.obs)

    def __getitem__(self, idx):
        # 根据索引返回对应的一条数据
        return {
            'obs': self.obs[idx],
            'action': self.actions[idx],
            'old_log_prob': self.log_probs[idx],
            'return': self.returns[idx],
            'advantage': self.advantages[idx]
        }
# ==========================================
# RL 参数设置
# ==========================================
num_rl_epochs = 1000       # PPO 大循环次数
episodes_per_epoch = 16    # 每次收集多少局游戏的数据来更新模型
ppo_update_epochs = 4      # 收集到一批数据后，用这批数据训练多少次
gamma = 0.99               # 奖励衰减因子 (折扣率)
worker_num = 8
batch_size = 64
waiting_time = 60.0
# print("🚀 启动强化学习 (PPO)...")

class TestNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 10) # 伪造一个简单的全连接层，输入输出都是 10 维（根据实际 obs 和动作空间调整）

    def forward(self, x):
        for key, value in x.items():
            logits = torch.zeros(value.size(0), 1) # 假设有 10 个动作，输出全零的 logits（均匀分布）
            logits[0] = 1.0 # 强制选择第一个动作，测试用
            break
        value = torch.zeros(logits.size(0), 1) # 简单起见，价值网络输出全零
        return logits, value
def load_model(model):
    save_dir = "/content/drive/MyDrive/STS_Models"
    os.makedirs(save_dir, exist_ok=True)

    # 优先查找 PPO 模型，如果没有则查找 BC 预训练模型
    ppo_files = glob.glob(os.path.join(save_dir, "ppo_epoch_*.pth"))
    bc_files = glob.glob(os.path.join(save_dir, "10layers_sts_bc_model_epoch_*.pth"))

    model_files = ppo_files if ppo_files else bc_files

    start_epoch = 0
    if model_files:
        def get_epoch_num(filename):
            match = re.search(r'epoch_(\d+)\.pth', filename)
            return int(match.group(1)) if match else -1

        latest_model_path = max(model_files, key=get_epoch_num)
        start_epoch = get_epoch_num(latest_model_path)

        # 始终先加载到 CPU，防止 GPU 显存碎裂
        model.load_state_dict(torch.load(latest_model_path, map_location='cpu'))
        print(f"\n✅ 成功加载权重: {latest_model_path}")

        # 如果是 PPO 模型，我们继续增加 Epoch；如果是 BC 模型，我们从头开始算 RL Epoch
        is_ppo = "ppo" in latest_model_path
        current_epoch = start_epoch if is_ppo else 0
        return current_epoch
    else:
        print("\n⚠️ 未找到任何预训练模型，将从头开始初始化...")
        return 0


def train(num_rl_epochs = 1000,       # PPO 大循环次数
  episodes_per_epoch = 16,    # 每次收集多少局游戏的数据来更新模型
  ppo_update_epochs = 4,      # 收集到一批数据后，用这批数据训练多少次
  gamma = 0.99  ,     # 奖励衰减因子 (折扣率)
  worker_num = 8,
  batch_size = 64,
  waiting_time = 60.0,):
    try:
        mp.set_start_method('fork', force=True)
    except RuntimeError:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = STSConfig()
    model = STSNetwork(config).cpu()
    start_epoch = load_model(model)
    model.share_memory()

    optimizer = optim.Adam(model.parameters(), lr=3e-4) # 3e-4 是 PPO 常用的学习率
    # 多进程池初始化
    # 注意：PyTorch 推荐用 'spawn' 模式来处理多进程
    pool = mp.Pool(processes=worker_num, initializer=init_worker)

    try:
        for epoch in range(start_epoch,num_rl_epochs):
            print(f"\n--- RL Epoch {epoch+1}/{num_rl_epochs} ---")

            # 1. 准备不同的随机种子
            seeds = [random.randint(0, 999999) for _ in range(episodes_per_epoch)]

            # 2. 分发任务，收集数据 (Rollout)
            # partial 可以帮我们把固定参数 (model, device) 绑定到函数上
            worker_func = partial(rl_worker_run, model=model, device="cpu")

            print("正在收集游戏轨迹...")
            # 多进程并发打游戏！
            async_result = pool.map_async(worker_func, seeds)
            try:
                trajectories = async_result.get(timeout=waiting_time)

            except mp.TimeoutError:
                print(f"\n⚠️ 警告: Epoch {epoch+1} 遭遇毒药种子，进程卡死超时！")
                print("💣 正在强行清理僵尸进程并放弃当前 Epoch 的数据...")
                pool.terminate()
                pool.join()
                pool = mp.Pool(processes=worker_num, initializer=init_worker)
                print("🔄 Pool 重启完毕，直接进入下一轮训练！")
                continue  # 直接跳过后续的模型更新，进入下一个 epoch
            except Exception as e:
                print(f"❌ 运行报错: {e}")
                continue

            while not async_result.ready():
                async_result.wait(1.0)
            trajectories = async_result.get()
            # print(f"数据收集完毕！共收集了 {len(trajectories)} 条轨迹。")
            # 3. 将所有轨迹拼接到一起 (Flatten)
            batch_obs = []
            batch_actions = []
            batch_rewards = []
            batch_values = []
            batch_log_probs = []
            batch_dones = []
            max_floors = []

            for traj in trajectories:
                max_floor = 0
                for step_data in traj:
                    batch_obs.append(step_data["obs"])
                    batch_actions.append(step_data["action"])
                    batch_rewards.append(step_data["reward"])
                    batch_values.append(step_data["value"])
                    batch_log_probs.append(step_data["log_prob"])
                    batch_dones.append(step_data["done"])
                    max_floor = max(max_floor, step_data["obs"]["global"][6].item())
                max_floors.append(max_floor)
            print(f"✅ 收集完毕！共收集了 {len(batch_actions)} 步数据。")
            print(f"平均 Reward: {sum(batch_rewards)/episodes_per_epoch:.2f}")
            print(f"平均floor: {sum(max_floors)/episodes_per_epoch:.0f}")

            # ==========================================
            # 4. 计算优势函数 (Advantage Estimation) - PPO 核心
            # ==========================================
            # 这里使用标准的 GAE (Generalized Advantage Estimation) 或简单的折扣奖励
            returns = []
            discounted_sum = 0
            # 逆序计算回报
            for reward, done in zip(reversed(batch_rewards), reversed(batch_dones)):
                if done:
                    discounted_sum = 0
                discounted_sum = reward + gamma * discounted_sum
                returns.insert(0, discounted_sum)

            returns = torch.tensor(returns, dtype=torch.float32).to(device)
            values = torch.tensor(batch_values, dtype=torch.float32).to(device)

            # 优势 = 实际回报 - 模型的预期评估
            advantages = returns - values
            # 标准化优势（有助于训练稳定）
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # ==========================================
            # 5. 执行 PPO 模型更新
            # ==========================================
            # 把数据塞进 DataLoader，像之前 BC 一样训练
            rl_dataset = PpoDataset(batch_obs, batch_actions, batch_log_probs, returns, advantages)
            rl_loader = DataLoader(rl_dataset, batch_size= batch_size, shuffle=True)
            model.to(device) # <--- 训练前搬到 GPU
            model.train()
            for ppo_epoch in range(ppo_update_epochs):
                for batch in rl_loader:
                    batch_obs_gpu = to_device(batch['obs'], device)
                    batch_actions_gpu = batch['action'].to(device)
                    batch_old_log_probs_gpu = batch['old_log_prob'].to(device)
                    batch_returns_gpu = batch['return'].to(device)
                    batch_advantages_gpu = batch['advantage'].to(device)
                    optimizer.zero_grad()

                    # 前向传播
                    logits, new_values = model(batch_obs_gpu)
                    dist = Categorical(logits=logits)
                    new_log_probs = dist.log_prob(batch_actions_gpu)

                    # --- PPO Actor Loss (截断的策略梯度) ---
                    ratio = torch.exp(new_log_probs - batch_old_log_probs_gpu)
                    surr1 = ratio * batch_advantages_gpu
                    surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * batch_advantages_gpu
                    actor_loss = -torch.min(surr1, surr2).mean()

                    # --- PPO Critic Loss (价值网络回归) ---
                    critic_loss = F.mse_loss(new_values.squeeze(-1), batch_returns_gpu)

                    # --- PPO Entropy Bonus (鼓励探索，防止选动作太死板) ---
                    entropy_loss = dist.entropy().mean()

                    # 总 Loss
                    total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy_loss

                    total_loss.backward()
                    optimizer.step()
            model.cpu()
            torch.cuda.empty_cache() # 释放 PyTorch 占用的未使用的显存
            print("✅ 模型更新完毕")

            # 保存新的强化学习模型
            if (epoch + 1) % 10 == 0:
                torch.save(model.state_dict(), f"/content/drive/MyDrive/STS_Models/ppo_epoch_{epoch+1}.pth")
    except KeyboardInterrupt:
        print("\n🛑 Caught KeyboardInterrupt! Terminating workers immediately...")
        pool.terminate() # <--- 关键！这会向子进程发送 SIGTERM，强行停止
        pool.join()      # 乖乖等待子进程彻底死透，回收僵尸进程
        print("✅ Workers 已清理。Colab 会话安全保留！")
        print("Workers terminated.")


if __name__ == "__main__":
  num_rl_epochs = 1000       # PPO 大循环次数
  episodes_per_epoch = 16    # 每次收集多少局游戏的数据来更新模型
  ppo_update_epochs = 4      # 收集到一批数据后，用这批数据训练多少次
  gamma = 0.99               # 奖励衰减因子 (折扣率)
  worker_num = 16        #线程数  
  batch_size = 64       
  waiting_time = 50.0     # 在这个事件之后会跳过该pool对应的epoch
  train(num_rl_epochs= num_rl_epochs, episodes_per_epoch= episodes_per_epoch, ppo_update_epochs= ppo_update_epochs, gamma= gamma, worker_num= worker_num, batch_size= batch_size, waiting_time= waiting_time)