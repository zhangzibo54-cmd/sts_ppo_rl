from rl_data_collecting import rl_worker_run
import torch
import torch.multiprocessing as mp
from functools import partial
import random
import torch.nn.functional as F

from torch.utils.data import DataLoader, Dataset
from torch.distributions import Categorical
import torch.optim as optim
import os
import signal
def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)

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
episodes_per_epoch = 1    # 每次收集多少局游戏的数据来更新模型
ppo_update_epochs = 4      # 收集到一批数据后，用这批数据训练多少次
gamma = 0.99               # 奖励衰减因子 (折扣率)
worker_num = 1
batch_size = 16
# print("🚀 启动强化学习 (PPO)...")

class TestNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 10) # 伪造一个简单的全连接层，输入输出都是 10 维（根据实际 obs 和动作空间调整）
        
    def forward(self, x):
        choice_count = x["mask_choices"].sum().item()
        for key, value in x.items():
            logits = torch.zeros(value.size(0), choice_count) # 假设有 10 个动作，输出全零的 logits（均匀分布）
            break
        value = torch.zeros(logits.size(0), 1) # 简单起见，价值网络输出全零
        return logits, value

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TestNetwork().to(device)
    # 让模型支持跨进程共享内存（重要！）
    model.share_memory()

    optimizer = optim.Adam(model.parameters(), lr=3e-4) # 3e-4 是 PPO 常用的学习率
    # 多进程池初始化
    # 注意：PyTorch 推荐用 'spawn' 模式来处理多进程
    ctx = mp.get_context('spawn')
    pool = ctx.Pool(processes= worker_num, initializer=init_worker)

    try:
        for epoch in range(num_rl_epochs):
            print(f"\n--- RL Epoch {epoch+1}/{num_rl_epochs} ---")
            
            # 1. 准备不同的随机种子
            seeds = [random.randint(0, 999999) for _ in range(episodes_per_epoch)]
            
            # 2. 分发任务，收集数据 (Rollout)
            # partial 可以帮我们把固定参数 (model, device) 绑定到函数上
            worker_func = partial(rl_worker_run, model=model, device="cpu")
            
            print("正在收集游戏轨迹...")
            # 多进程并发打游戏！
            async_result = pool.map_async(worker_func, seeds)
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
            
            for traj in trajectories:
                for step_data in traj:
                    batch_obs.append(step_data["obs"])
                    batch_actions.append(step_data["action"])
                    batch_rewards.append(step_data["reward"])
                    batch_values.append(step_data["value"])
                    batch_log_probs.append(step_data["log_prob"])
                    batch_dones.append(step_data["done"])
                    
            print(f"✅ 收集完毕！共收集了 {len(batch_actions)} 步数据。")
            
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
            
            # # 优势 = 实际回报 - 模型的预期评估
            # advantages = returns - values 
            # # 标准化优势（有助于训练稳定）
            # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            # # ==========================================
            # # 5. 执行 PPO 模型更新
            # # ==========================================
            # # 把数据塞进 DataLoader，像之前 BC 一样训练
            # rl_dataset = PpoDataset(batch_obs, batch_actions, batch_log_probs, returns, advantages)
            # rl_loader = DataLoader(rl_dataset, batch_size= batch_size, shuffle=True)
            
            # model.train()
            # for ppo_epoch in range(ppo_update_epochs):
            #     for batch in rl_loader:
            #         optimizer.zero_grad()
                    
            #         # 前向传播
            #         logits, new_values = model(batch['obs'])
            #         dist = Categorical(logits=logits)
            #         new_log_probs = dist.log_prob(batch['action'])
                    
            #         # --- PPO Actor Loss (截断的策略梯度) ---
            #         ratio = torch.exp(new_log_probs - batch['old_log_prob'])
            #         surr1 = ratio * batch['advantage']
            #         surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * batch['advantage']
            #         actor_loss = -torch.min(surr1, surr2).mean()
                    
            #         # --- PPO Critic Loss (价值网络回归) ---
            #         critic_loss = F.mse_loss(new_values.squeeze(-1), batch['return'])
                    
            #         # --- PPO Entropy Bonus (鼓励探索，防止选动作太死板) ---
            #         entropy_loss = dist.entropy().mean()
                    
            #         # 总 Loss
            #         total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy_loss
                    
            #         total_loss.backward()
            #         optimizer.step()
                    
            # print(f"🤖 模型更新完毕！平均 Reward: {sum(batch_rewards)/episodes_per_epoch:.2f}")

            # # 保存新的强化学习模型
            # if (epoch + 1) % 10 == 0:
            #     torch.save(model.state_dict(), f"/content/drive/MyDrive/STS_Models/ppo_epoch_{epoch+1}.pth")
    except KeyboardInterrupt:
        print("\n🛑 Caught KeyboardInterrupt! Terminating workers immediately...")
        pool.terminate() # <--- 关键！这会向子进程发送 SIGTERM，强行停止
        os._exit(1)
        print("Workers terminated.")


if __name__ == "__main__":
    main()