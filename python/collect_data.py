from glob import glob
import os
import sts_module

import sys
import io
import numpy as np
import pickle
import gzip
import multiprocessing
from datetime import datetime
import glob, pickle, gzip
import traceback
import uuid
# 强制标准输出使用 utf-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

SEED = 40
BATTLE_STATE_ID = 9
GAME_COUNT = 1000
CHUNK_SIZE = 10000
DATA_DIR = "./data/chunks"
os.makedirs(DATA_DIR, exist_ok=True)
# To do: 
# 1. 把数据分类到不同种类token里面，并用一个字典来储存；//不直接拼接是因为维度不同问题
# {token_type:[token1, token2, mask0,mask1] token_type_max_num: int,...}
# 2.对不同token做不同的encoder，采用MLP（ EMB(ID) cat MLP(conti) ）
# 3.把所有token拼接到一起，包括mask，同时把mask也拼接到一起，送入一个Transformer
#   注意查询数量规定为最大choices数量加一个1（value 查询） 
#   注意只需要最后输出的时候手动去掉无效动作？
def worker_run(seed):
    run_id = uuid.uuid4().hex[:12]
    sim = sts_module.RLSimulator()
    expert = sts_module.RLExpert()

    sim.reset(seed)
    expert.simulation_count = 2000
    local_trajectory = []
    print("Simulation reset: Seed =", seed, flush=True)
    while True:
        # 1. 检查库存
        # print("begin new action cycle")
        if expert.is_queue_empty():
            # 2. 如果没货了，根据当前状态进货
            if sim.gc.screenState == BATTLE_STATE_ID:
                expert.plan_battle(sim.bc)
            else:
                expert.plan_out_of_combat(sim.gc)
        # 3. 取货
        action = expert.pop_action()
        
        # 4. 转录state and action 并打印
        sim.CollectData(action)
        obs_dict = sim.get_observation_dict()
        # print_observation_debug(sim)
        # print_choice_debug(sim)
        # check_obs_dict(obs_dict)
        if obs_dict["real_choice_idx"] != -1:
            local_trajectory.append(obs_dict)
        # 5. 执行
        reward, done = sim.step(action) #包含了填充选中动作
        # print_choice_debug(sim)
        
        if done:
            break
    data_count = len(local_trajectory)
    if data_count > 0:
        # 文件名带上 seed 防止冲突\
        filename = f"seed_{seed}_{run_id}.pkl.gz"
        save_path = os.path.join(DATA_DIR, filename)
        payload = {
            "meta": {
                "seed": seed,
                "run_id": run_id,
                "total_steps": data_count,
                "expert_type": f"MCTS_{expert.simulation_count}" # 记录一下生成策略
            },
            "data": local_trajectory
        }
        
        # 使用 gzip 压缩存储，减小硬盘占用
        with gzip.open(save_path, 'wb') as f:
            pickle.dump(payload, f)
            
    # 4. 只返回一个数字给主进程，内存开销几乎为 0
    return data_count

def main():   
    seeds = [SEED + i for i in range(GAME_COUNT)]
    num_workers = max(1, int(multiprocessing.cpu_count() * 0.75))
    
    global_buffer = []
    chunk_counter = 0
    
    print(f"🚀 Start collecting with {num_workers} workers...")
    total_steps = 0
    finished_games = 0

    pool = multiprocessing.Pool(num_workers)
    
    try:
        # 主进程只负责计数和打印进度
        iterator = pool.imap_unordered(worker_run, seeds)
        
        for step_count in iterator:
            total_steps += step_count
            finished_games += 1
            
            if finished_games % 10 == 0:
                print(f"Progress: {finished_games}/{GAME_COUNT}, total steps:{total_steps}", flush=True)
        
        # 正常结束
        pool.close()
        pool.join()
        
    except KeyboardInterrupt:
        print("\n🛑 Caught KeyboardInterrupt! Terminating workers immediately...")
        pool.terminate() # <--- 关键！这会向子进程发送 SIGTERM，强行停止
        pool.join()      # 等待子进程清理
        print("Workers terminated.")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        traceback.print_exc() # 打印详细错误
        pool.terminate() # 出错也强行停止
        pool.join()
        
    print(f"✅ All done! Total steps: {total_steps}")


def save_chunk(data_chunk, chunk_id):
    """将积累的一批数据存盘"""
    filename = os.path.join(DATA_DIR, f"data_chunk_{chunk_id}_{len(data_chunk)}.pkl.gz")
    print(f"📦 Dumping chunk {chunk_id} with {len(data_chunk)} samples...", flush=True)
    with gzip.open(filename, 'wb') as f:
        pickle.dump(data_chunk, f)
    
def print_choice_debug(sim):
    i= int(sim.obstate.real_choice_idx)
    print("🔍real choice idx: ", i,flush=True)
    c =sim.obstate.choices[i]
    info = f"Type={c.type}"     
    if c.card.id != 0: 
        info += f" | CardID={int(c.card.id)}"
    if c.monster.id != 0:
        info += f" | TargetMonID={int(c.monster.id)}"
    
    if c.use_potion_id != 0:
        info += f" | PotionID={int(c.use_potion_id)}"
    if c.relic_id_plus1 != 0:
        info += f" | RelicID={int(c.relic_id_plus1)}"
    if c.is_end_turn:
        info += " | EndTurn"
    if c.is_skipping_battle_card_select:
        info += " | SkipBattleCardSelect"
    if c.selected:
        info += " [SELECTED]"
    print(f"     [{i}] {info}", flush=True)

def print_observation_debug(sim):
    """
    直接读取 C++ 暴露给 Python 的 obstate 对象，验证数据准确性
    """
    obs = sim.obstate
    
    print("\n🔍 [Observation Truth Check]")
    
    # 1. 基础全局信息
    print(f"  Global: HP={obs.hp:.0f}/{obs.max_hp:.0f} | Energy={obs.energy_current:.0f}/{obs.energy_max:.0f} | Block={obs.block:.0f}")
    print(f"  Floor: {obs.floor:.0f} | Valid Cards: {obs.valid_card_count} | Phase: {obs.phase}")

    # 2. 怪物信息 (MonsterData)
    # 你的 pybind 将 monsters 暴露为一个 list
    monsters = obs.monsters 
    active_monsters = [m for m in monsters] # 过滤掉死掉的
    
    if active_monsters:
        print(f"  Monsters ({len(active_monsters)} active):")
        for i, m in enumerate(monsters):
            # 只有活着的才打印详细信息
            if m.hp > 0:
                print(f"     [{i}] ID={int(m.id)} | HP={int(m.hp)}/{int(m.max_hp)} | Block={int(m.block)}")
    else:
        print("  Monsters: None active")

    # 3. 选项信息 (ChoiceData) - 这是 RL Agent 做决策的依据
    choices = obs.choices
    if choices:
        print(f"   Choices (Total {obs.choice_count}):")
        for i, c in enumerate(choices):
            # ChoiceData 结构非常丰富，我们根据类型打印关键信息
            info = f"Type={c.type}"
            
            # 如果是卡牌选择，打印卡牌 ID
            if c.card.id != 0: 
                info += f" | CardID={int(c.card.id)}"
            
            # 如果是指向性动作，打印目标怪物 ID
            if c.monster.id != 0:
                info += f" | TargetMonID={int(c.monster.id)}"
            
            if c.use_potion_id != 0:
                info += f" | PotionID={int(c.use_potion_id)}"
            if c.relic_id_plus1 != 0:
                info += f" | RelicID={int(c.relic_id_plus1)}"
            if c.is_end_turn:
                info += " | EndTurn"
            if c.is_skipping_battle_card_select:
                info += " | SkipBattleCardSelect"
                
            # 打印被选中的标记 (Selected)
            if c.selected:
                info += " [SELECTED]"
                
            print(f"     [{i}] {info}")
    else:
        print("  🤔 Choices: None available")
        
    print("----------------------------------------\n", flush=True)

def check_obs_dict(obs_dict):
        # 在 Python 脚本中检查
    choices_array = obs_dict['choices']
    # 打印第一个选项（Index 0）的前 20 个特征
    print("First Choice Feats:", choices_array[0][:20]) 
    # 检查整个矩阵是否全是 0
    if np.all(choices_array == 0):
        print("❌ CRITICAL: Choice tensor is all zeros!")
    else:
        print("✅ Choice tensor has data.")

    # print("monsters:", obs_dict['monsters'])

def print_obs_dict_info(obs_dict):
    print("\n🔍 [Observation Dict Check]")
    for key, value in obs_dict.items():
        print(f"key:{key}")
        print(f"value:{value}")
    print("----------------------------------------\n", flush=True)


if __name__ == "__main__":
    # multiprocessing.freeze_support()
    main()