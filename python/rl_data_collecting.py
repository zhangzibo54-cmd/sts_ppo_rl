from unittest import result

import sts_module
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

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
    _, done = sim.step_by_idx(idx)
    s_tp1 = sim.get_observation_dict() #正是这个地方导致我们把gc设置为空后还在访问它，导致崩溃
    reward = compute_reward(s_t, s_tp1)
    return reward, done

def compute_reward(s_t, s_tp1):
    s_t_hp = s_t["global"][3].item() # 当前HP
    s_tp1_hp = s_tp1["global"][3].item() # 下一步HP
    s_t_floor = s_t["global"][6].item() # 当前楼层
    s_tp1_floor = s_tp1["global"][6].item() # 下一步
    return s_tp1_hp - s_t_hp + (s_tp1_floor - s_t_floor) * 0.1 # 以 HP 变化为主，楼层提升也有奖励但权重较小

def rl_worker_run(seed, model, device="cpu"):
    """
    让模型自己玩一局游戏，收集一局完整的轨迹数据
    """
    sim = sts_module.RLSimulator()
    sim.reset(seed)
    local_trajectory = []
    
    # 确保模型在推理模式，且在 CPU 上运行（子进程通常用 CPU 推理更稳，或者分配到特定 GPU）
    model.eval() 
    old_floor = 0
    while True:
        # 1. 获取当前状态字典
        obs_dict = sim.get_observation_dict()
        # # print("当前楼层: ",obs_dict["global"][6])
        # # print("当前状态: ",obs_dict["global"])
        # # print("当前选择0： ",obs_dict["choices"][0])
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
        if old_floor != obs_dict["global"][6].item():
            print(f"Worker {seed}: 当前楼层 {obs_dict['global'][6].item()}", flush=True)
            old_floor = obs_dict["global"][6].item()

        if done:
            print("游戏结束，退出循环。")
            break
        # print(f"Worker {seed}: 选择动作 idx={idx} (合法选项数量={choice_count})", flush=True)
    # 直接把内存里的列表返回给主进程，不再存入硬盘！
    return local_trajectory


