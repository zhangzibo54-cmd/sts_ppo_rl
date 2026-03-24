import sts_module
import torch
import numpy as np

# 1. 初始化环境（假设你有对应的 Environment 类，或者直接创建 Obs）
# 这里假设你有一个函数能生成一个测试用的 ObservationState
# 如果没有，你可能需要先绑定 Simulator 类来产生 Obs
print("Loading module...")
# C:/Users/1`   QQQQQzhangzibo/anaconda3/envs/pytorch/python.exe

# 假设我们在 C++ 里加了一个测试函数 make_test_obs()
# obs = sts_module.make_test_obs() 
# 或者从 env 获取
# env = sts_module.StSEnvironment()
# obs = env.reset()

# --- 模拟一个 Obs 对象进行测试 ---
# (注意：如果 ObservationState 没有绑定构造函数，你需要在 C++ 绑定中加上 .def(py::init<>()))
obs = sts_module.ObservationState() 



# 2. 验证标量读写
obs.hp = 80.0
obs.floor = 1.0
print(f"HP: {obs.hp}, Floor: {obs.floor}") # 应该输出 80.0, 1.0

# 3. 验证 Tensor (零拷贝测试)
# 全局特征
global_tensor = torch.from_numpy(obs.global_features)
print(f"Global Tensor Shape: {global_tensor.shape}") # 应为 [64]

# 手牌矩阵
# 只有当 valid_card_count > 0 时才有意义，否则可能是空或者全0
obs.valid_card_count = 2
cards_tensor = torch.from_numpy(obs.cards_matrix)
print(f"Cards Matrix Shape: {cards_tensor.shape}") # 应为 [2, FeatureNum]

# 4. 验证复杂对象 (怪物 & 选项)
# 注意：这需要底层 C++ 数据已经填充
monsters = obs.monsters
print(f"Monster List Length: {len(monsters)}")
if len(monsters) > 0:
    print(f"First Monster HP: {monsters[0].hp}")

choices = obs.choices
print(f"Choices List Length: {len(choices)}")