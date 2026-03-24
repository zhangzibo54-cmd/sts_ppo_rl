#@title Encoder and Network
import torch
import torch.nn as nn
import math
class STSConfig:
    d_model = 128

    # --- Embedding 词表大小 (Vocab Size) ---
    # 假设你的数据 ID 范围是 0~499 (0是Padding)，这里就设 500
    max_card_id = 500
    max_card_type = 10
    max_card_loc = 10

    max_monster_id = 200
    max_monster_move = 200

    max_potion_id = 200

    # 历史动作长度 (必须与 C++ 一致)
    max_action_memory = 1

    # --- Global ID Configs (Vocab Sizes) ---
    max_screen_type = 20       # EVENT, MAP, SHOP, COMBAT...
    max_select_type = 20       # UPGRADE, REMOVE, TRANSFORM...
    max_phase = 100             # PLAYER_TURN, ENEMY_TURN...
    max_input_state = 20       # CARD_SELECT, NONE...
    max_select_task = 30

    max_room_type =10         # SHOP, REST, MONSTER, ELITE...
    max_event_id = 200         # 各种随机事件 ID

    max_char_id = 5            # Ironclad, Silent, Defect, Watcher
    max_ascension = 30         # 0 ~ 20
    max_act = 10                # 1 ~ 4

    base_global_dim = 64
    player_buff_dim = 87
    # --- Map Configs ---
    max_room_id = 20
    map_height = 20     # Y 坐标最大值 (实际约15)
    map_width = 20      # X 坐标最大值 (实际约7)

    max_reward_type = 10

    max_gc_idx = 100

    max_relic_id = 300

    # Resource: Potion Action (使用, 丢弃, 购买...)
    max_potion_act = 10

    # Resource: Key Type (红/蓝/绿钥匙)
    max_key_type = 10


import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalEncoder(nn.Module):
    def __init__(self, config):
        """
        Args:
            config: 配置类
            total_input_dim: C++ 返回的 global 向量总长度 (例如 500)
        """
        super().__init__()

        # ==========================================
        # 1. 定义 11 个 Embedding 层
        # ==========================================
        # 维度设计原则：类别越多，维度越大。类别少(如Act)，维度小。
        self.emb_screen = nn.Embedding(config.max_screen_type, 8)
        self.emb_sel_type = nn.Embedding(config.max_select_type, 4)
        self.emb_phase = nn.Embedding(config.max_phase, 4)

        self.emb_input = nn.Embedding(config.max_input_state, 4)
        self.emb_sel_task = nn.Embedding(config.max_select_task, 4)

        self.emb_last_room = nn.Embedding(config.max_room_type, 8)
        self.emb_cur_event = nn.Embedding(config.max_event_id, 16) # 事件较多
        self.emb_cur_room = nn.Embedding(config.max_room_type, 8)

        self.emb_char = nn.Embedding(config.max_char_id, 4)
        self.emb_asc = nn.Embedding(config.max_ascension, 8)
        self.emb_act = nn.Embedding(config.max_act, 4)

        # 计算 Embedding 总输出维度
        # 8+4+4 + 4+4 + 8+16+8 + 4+8+4 = 72
        self.emb_out_dim = 72

        # ==========================================
        # 2. 定义数值特征处理 (MLP)
        # ==========================================
        # 你的 ID 插入在中间，所以数值特征被切成了两段
        self.start_idx = config.base_global_dim # 64
        self.num_ids = 11 # 共有 11 个 ID

        # 数值特征总数 = 总长 - 11个ID
        self.num_feat_dim = 320 - self.num_ids

        self.num_mlp = nn.Sequential(
            nn.Linear(self.num_feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64) # 压缩到 64
        )

        # ==========================================
        # 3. 最终融合
        # ==========================================
        # 输入: Emb(72) + Num(64) = 136
        self.out_mlp = nn.Sequential(
            nn.Linear(72 + 64, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

    def forward(self, x):
        # x: [Batch, Total_Dim] (Float Tensor)

        # ==========================================
        # A. 切片：提取中间的 ID
        # ==========================================
        # 假设 ID 在索引 [start : start+11]
        s = self.start_idx
        e = self.start_idx + self.num_ids

        # 取出这一段，并转为 Long (整数)
        ids = x[:, s:e].long()

        # 依次送入 Embedding (注意顺序必须和 C++ push 的顺序一致)
        # ids[:, 0] -> screen_type
        # ids[:, 1] -> card_select_type ...
        e1 = self.emb_screen(ids[:, 0])
        e2 = self.emb_sel_type(ids[:, 1])
        e3 = self.emb_phase(ids[:, 2])
        e4 = self.emb_input(ids[:, 3])
        e5 = self.emb_sel_task(ids[:, 4])
        e6 = self.emb_last_room(ids[:, 5])
        e7 = self.emb_cur_event(ids[:, 6])
        e8 = self.emb_cur_room(ids[:, 7])
        e9 = self.emb_char(ids[:, 8])
        e10 = self.emb_asc(ids[:, 9])
        e11 = self.emb_act(ids[:, 10])

        # 拼接所有 Embedding
        emb_feat = torch.cat([e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11], dim=-1)

        # ==========================================
        # B. 切片：提取两头的数值特征
        # ==========================================
        # 第一段: [0 : start]
        num_part1 = x[:, :s]

        # 第二段: [end : 末尾]
        num_part2 = x[:, e:]

        # 拼接并过 MLP
        num_raw = torch.cat([num_part1, num_part2], dim=-1)
        num_feat = self.num_mlp(num_raw)

        # ==========================================
        # C. 融合
        # ==========================================
        combined = torch.cat([emb_feat, num_feat], dim=-1)
        out = self.out_mlp(combined)

        # 增加序列维度 [Batch, 128] -> [Batch, 1, 128]
        return out.unsqueeze(1)

class PlayerBuffEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.input_dim = config.player_buff_dim
        self.d_model = config.d_model

        # 定义 MLP 网络
        # 结构：Input(87) -> Hidden(256) -> ReLU -> LayerNorm -> Output(128) -> LayerNorm
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 256), # 先升维提取特征
            nn.LayerNorm(256),              # 归一化，加速收敛
            nn.ReLU(),
            nn.Linear(256, self.d_model),   # 降维到 128
            nn.LayerNorm(self.d_model),      # 最后再归一化一次，对 Transformer 很重要
            nn.ReLU()
            )

    def forward(self, x):
        """
        x: [Batch, Buff_Dim]  (例如 [32, 87])
        """
        # 1. MLP 映射
        out = self.mlp(x)  # -> [Batch, 128]

        # 2. 增加序列维度 (变成一个 Token)
        # 最终形状: [Batch, 1, 128]
        return out.unsqueeze(1)


class CardEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        # 1. 直接使用 config 大小，不再 +1
        # 前提：你的数据 ID 必须严格小于 config.max_card_id
        self.embed_id = nn.Embedding(config.max_card_id, 64, padding_idx=0)
        self.embed_type = nn.Embedding(config.max_card_type, 16, padding_idx=0)
        self.embed_loc = nn.Embedding(config.max_card_loc, 16, padding_idx=0)

        # 2. 数值特征 (9维)
        self.num_mlp = nn.Linear(9, 64)

        # 3. 融合
        self.out_mlp = nn.Sequential(
            nn.Linear(64 + 16 + 16 + 64, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

    def forward(self, x, base = 0):
        # x: [Batch, N, 12]

        # ID 转 Long 即可，不需要 +1 偏移
        id_idx = x[:, :,base + 0].long()
        type_idx = x[:, :,base + 1].long()
        loc_idx = x[:, :,base + 2].long()

        emb_id = self.embed_id(id_idx)
        emb_type = self.embed_type(type_idx)
        emb_loc = self.embed_loc(loc_idx)

        num_vals = x[:, :, base + 3: base + 12]
        emb_num = self.num_mlp(num_vals)

        combined = torch.cat([emb_id, emb_type, emb_loc, emb_num], dim=-1)
        return self.out_mlp(combined)


class MonsterEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.history_len = config.max_action_memory

        # 1. IDs - 直接使用 Config 大小
        self.embed_id = nn.Embedding(config.max_monster_id, 32, padding_idx=0)
        self.embed_move = nn.Embedding(config.max_monster_move, 16, padding_idx=0)

        # 2. 数值特征维度计算
        # C++ 总维度 55 - (ID 1 + Move 1 + Hist 1) = 52
        self.num_mlp = nn.Linear(52, 64)

        # 3. 融合
        input_dim = 32 + 16 + (16 * self.history_len) + 64
        self.out_mlp = nn.Sequential(
            nn.Linear(input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

    def forward(self, x, base = 0):
        # x: [Batch, N, 55]

        # A. ID 特征
        id_emb = self.embed_id(x[:, :, base + 0].long())
        move_emb = self.embed_move(x[:, :, base + 4].long())

        # B. 历史特征 (共享 embed_move)
        hist_idx = x[:, :, base + 55 - self.history_len: base + 55].long()
        hist_emb = self.embed_move(hist_idx) # [B, N, 1, 16]
        hist_flat = hist_emb.flatten(start_dim=2) # [B, N, 16]

        # C. 数值特征 (跳过 ID 列)
        num_part1 = x[:, :, base + 1: base  + 4]
        num_part2 = x[:, :, base + 5:base + 55 - self.history_len]
        num_vals = torch.cat([num_part1, num_part2], dim=-1)

        emb_num = self.num_mlp(num_vals)

        # D. 拼接
        combined = torch.cat([id_emb, move_emb, hist_flat, emb_num], dim=-1)
        return self.out_mlp(combined)


class PotionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        # 1. 定义 Embedding (ID 特征)
        # config.max_potion_id: 药水种类上限 (如 100)
        # padding_idx=0: 保证空槽位输出全 0
        self.embed_id = nn.Embedding(config.max_potion_id, 32, padding_idx=0)

        # 2. 定义数值特征处理 (预留接口)
        # 目前 C++ 里 POTION_FEAT_DIM = 1 (只有ID)，所以这里数值维度是 0
        # 如果以后加了特征，这里改为 nn.Linear(num_feats, 32) 即可
        self.num_feat_dim = 0

        # 3. 融合层 (Projection)
        # 输入维度: 32 (ID Embedding) + 0 (数值)
        input_dim = 32 + self.num_feat_dim

        self.out_mlp = nn.Sequential(
            nn.Linear(input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

    def forward(self, x, base=0):
        """
        Args:
            x: 输入张量 [Batch, N, Dim]
            base: 药水 ID 在 Dim 维度上的起始索引 (默认 0)
        """

        # ==========================================
        # 1. 提取 ID 并 Embedding
        # ==========================================
        # 利用 base 进行偏移切片
        p_idx = x[:, :, base + 0].long()
        p_emb = self.embed_id(p_idx) # [Batch, N, 32]

        # ==========================================
        # 2. (可选) 提取数值特征
        # ==========================================
        # 如果以后有数值特征，写法类似 CardEncoder:
        # num_vals = x[:, :, base+1 : base+1+self.num_feat_dim]
        # num_emb = self.num_mlp(num_vals)
        # combined = torch.cat([p_emb, num_emb], dim=-1)

        # 目前直接用 embedding
        combined = p_emb

        # ==========================================
        # 3. 输出映射到 d_model
        # ==========================================
        return self.out_mlp(combined) # [Batch, N, 128]

class MapEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        # ==========================================
        # 1. 唯一的 Embedding: Room ID
        # ==========================================
        # 只把房间类型映射为向量，因为房间类型是离散的，没有大小关系
        self.embed_room = nn.Embedding(config.max_room_id, 32, padding_idx=0)

        # ==========================================
        # 2. 数值特征 MLP
        # ==========================================
        # 输入维度: X, Y, Edge1, Edge2, Edge3, Burned, Player = 7 个特征
        self.num_input_dim = 7

        # 使用 MLP 提取这些数值的空间关系
        # LayerNorm 在这里非常重要，因为它能自动处理不同量纲的输入（比如 Y是15，Burned是1）
        self.num_mlp = nn.Sequential(
            nn.Linear(self.num_input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )

        # ==========================================
        # 3. 最终融合
        # ==========================================
        # Room(32) + Numeric(64) = 96
        self.out_mlp = nn.Sequential(
            nn.Linear(32 + 64, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

        # 定义归一化常数 (避免硬编码，最好在 Config 里写)
        # 假设地图最大高度 14，最大节点数 100
        self.scale_xy = 14.0
        self.scale_edge = 100.0

    def forward(self, x):
        """
        x: [Batch, N, 8]
        Cols: 0:Room, 1:X, 2:Y, 3:E1, 4:E2, 5:E3, 6:Burn, 7:Player
        """

        # ==========================================
        # A. Room Embedding
        # ==========================================
        room_idx = x[:, :, 0].long()
        room_emb = self.embed_room(room_idx) # [B, N, 32]

        # ==========================================
        # B. 数值特征处理
        # ==========================================
        # 取出后 7 列
        nums = x[:, :, 1:]

        # 【关键优化】: 简单的手动归一化 (Log-scale 或者 Linear-scale)
        # 这一步不是必须的，但能让训练更稳。
        # 如果不做，LayerNorm 也能扛得住，但收敛会慢一点。

        # 送入 MLP
        num_emb = self.num_mlp(nums) # [B, N, 64]

        # ==========================================
        # C. 拼接
        # ==========================================
        combined = torch.cat([room_emb, num_emb], dim=-1)

        return self.out_mlp(combined)

class ChoiceEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        # ==========================================
        # 1. 复用现有的 Encoders (Sub-Modules)
        # ==========================================
        self.card_enc = CardEncoder(config)
        self.mon_enc = MonsterEncoder(config)
        self.potion_enc = PotionEncoder(config)

        # ==========================================
        # 2. 定义 5 个新 ID 的 Embeddings
        # ==========================================
        # config 中需要补充这些 max_id
        # padding_idx=0 依然保留，用于处理空值

        # Meta: Reward Type (卡牌奖励, 药水奖励, 金币...)
        self.embed_reward = nn.Embedding(config.max_reward_type, 16, padding_idx=0)

        # Meta: GC Index (Grand Child Index, 用于多层菜单)
        self.embed_gc = nn.Embedding(config.max_gc_idx, 8, padding_idx=0)

        # Resource: Relic ID (遗物)
        self.embed_relic = nn.Embedding(config.max_relic_id, 32, padding_idx=0)

        # Resource: Potion Action (使用, 丢弃, 购买...)
        self.embed_pot_act = nn.Embedding(config.max_potion_act, 8, padding_idx=0)

        # Resource: Key Type (红/蓝/绿钥匙)
        self.embed_key = nn.Embedding(config.max_key_type, 4, padding_idx=0)

        # ==========================================
        # 3. 数值特征处理 (Meta Flags + Gold)
        # ==========================================
        # Meta Flags: selected(1), multi(1), end(1), skip(1) -> Index 2,3,4,5
        # Resource: Gold Gain(1) -> Index 73 + 4 = 77
        # 总共 5 个数值特征
        self.num_feat_dim = 5
        self.num_mlp = nn.Sequential(
            nn.Linear(self.num_feat_dim, 32),
            nn.ReLU()
        )

        # ==========================================
        # 4. 最终融合层 (Fusion)
        # ==========================================
        # 计算拼接后的总维度:
        # Sub-Encoders: 128(Card) + 128(Mon) + 128(Potion) = 384
        # New IDs: 16(Reward) + 8(GC) + 32(Relic) + 8(PotAct) + 4(Key) = 68
        # Numeric: 32
        # Total = 384 + 68 + 32 = 484

        self.out_mlp = nn.Sequential(
            nn.Linear(484, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU()
        )

        # ==========================================
        # 5. 定义偏移量常量 (硬编码或从 config 读)
        # ==========================================
        self.META_LEN = 6
        self.CARD_LEN = 12
        self.MON_LEN = 55

        # 计算各段起始位置
        self.base_card = self.META_LEN                  # 6
        self.base_mon = self.base_card + self.CARD_LEN  # 18
        self.base_res = self.base_mon + self.MON_LEN    # 73

    def forward(self, x):
        """
        x: [Batch, N_Choices, Full_Dim]
        """
        # ==========================================
        # A. 调用子 Encoder (复用代码)
        # ==========================================
        # 1. Card Encoder (Offset = 6)
        # 如果当前选项不是卡牌，这里的数据全是 0，Encoder 输出全 0 或 Bias (可学习的"非卡牌"向量)
        feat_card = self.card_enc(x, base=self.base_card) # [B, N, 128]

        # 2. Monster Encoder (Offset = 18)
        feat_mon = self.mon_enc(x, base=self.base_mon)    # [B, N, 128]

        # 3. Potion Encoder (Offset = 73 + 1 = 74)
        # 注意：Resource 段的第 1 个位置是 Potion ID
        feat_potion = self.potion_enc(x, base=self.base_res + 1) # [B, N, 128]

        # ==========================================
        # B. 处理新的 5 个 ID
        # ==========================================
        # Meta IDs
        id_reward = x[:, :, 0].long()
        id_gc = x[:, :, 1].long()

        # Resource IDs (在 Resource 段内)
        # Res start at 73.
        # 73: Relic, 74: PotionID(已处理), 75: Action, 76: Key
        id_relic = x[:, :, self.base_res + 0].long()
        id_pot_act = x[:, :, self.base_res + 2].long()
        id_key = x[:, :, self.base_res + 3].long()

        emb_reward = self.embed_reward(id_reward)
        emb_gc = self.embed_gc(id_gc)
        emb_relic = self.embed_relic(id_relic)
        emb_pot_act = self.embed_pot_act(id_pot_act)
        emb_key = self.embed_key(id_key)

        # ==========================================
        # C. 处理数值特征 (Meta Flags + Gold)
        # ==========================================
        # Meta Flags: Index 2, 3, 4, 5
        nums_meta = x[:, :, 2:6]

        # Gold: Index 73 + 4 = 77
        nums_gold = x[:, :, self.base_res + 4].unsqueeze(-1) # 保持维度一致 [B, N, 1]

        # 拼接数值
        nums_all = torch.cat([nums_meta, nums_gold], dim=-1) # [B, N, 5]
        feat_num = self.num_mlp(nums_all) # [B, N, 32]

        # ==========================================
        # D. 大一统融合 (Concatenation)
        # ==========================================
        combined = torch.cat([
            feat_card,      # 128
            feat_mon,       # 128
            feat_potion,    # 128
            emb_reward,     # 16
            emb_gc,         # 8
            emb_relic,      # 32
            emb_pot_act,    # 8
            emb_key,        # 4
            feat_num        # 32
        ], dim=-1)

        # 映射回 d_model
        return self.out_mlp(combined) # [B, N, 128]





#@title STSNetwork


class STSNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # ==============================================================
        # 1. 初始化所有组件 (零部件)
        # ==============================================================
        # 状态编码器 (State Encoders)
        self.global_enc = GlobalEncoder(config) # 需确认 global 总维度
        self.buff_enc = PlayerBuffEncoder(config)
        self.card_enc = CardEncoder(config)
        self.mon_enc = MonsterEncoder(config)
        self.potion_enc = PotionEncoder(config)  # 用于药水栏
        self.map_enc = MapEncoder(config)

        # 选项编码器 (Choice Encoder)
        self.choice_enc = ChoiceEncoder(config)

        self.type_embed = nn.Embedding(7, config.d_model)

        # 定义索引常量，防止写乱
        self.TYPE_GLOBAL = 0
        self.TYPE_BUFF = 1
        self.TYPE_POTION = 2
        self.TYPE_MONSTER = 3
        self.TYPE_CARD = 4
        self.TYPE_MAP = 5
        self.TYPE_CHOICE = 6 # 如果用于最后决策

        # ==============================================================
        # 2. 核心 Transformer (大脑)
        # ==============================================================
        # batch_first=True 方便我们处理 [Batch, Seq, Dim]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=4,
            dim_feedforward=512,
            batch_first=True,
            norm_first=True # 现代 Transformer 推荐 Norm-Firstz
        )
        self.state_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

        # ==============================================================
        # 3. Decoder (负责评估选项)
        # ==============================================================
        # 这里的 Decoder Layer 包含两个 Attention：
        #   a. Self-Attention: 选项之间互相看 (用于比较优劣)
        #   b. Cross-Attention: 选项看局势 (Query=Choice, Key/Value=State) <--- 核心！
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=4,
            dim_feedforward=512,
            batch_first=True,
            norm_first=True
        )
        # 2层 Decoder 足够让选项和局势充分交互
        self.choice_decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)

        # ==============================================================
        # 4. 评分头
        # ==============================================================
        self.value_query = nn.Parameter(torch.randn(1, 1, config.d_model))

        # Policy Head (输出 logits)
        self.policy_head = nn.Linear(config.d_model, 1)

        # Value Head (输出 value) - 现在接在 Decoder 后面
        self.value_head = nn.Linear(config.d_model, 1)

    def forward(self, batch_dict):
        """
        Args:
            batch_dict (dict): 包含 'global', 'cards', 'monsters' 等 Tensor 的字典
                               所有 Tensor 应该已经在 GPU 上了
        Returns:
            logits (Tensor): [Batch, N_Choices]

        """

        # ==============================================================
        # Step 1: 独立编码各个部分 (Encoding State)
        # ==============================================================
        # 这里的关键是：所有 Encoder 输出维度都是 [B, N, d_model]

        # 1. Global: [B, 1, 128]
        emb_global = self.global_enc(batch_dict['global'])

        # 2. Buffs: [B, 1, 128]
        emb_buffs = self.buff_enc(batch_dict['player_buffs'])

        # 3. Potions (药水栏): [B, 3, 128]
        # 注意: 药水栏 base=0
        emb_potions = self.potion_enc(batch_dict['potions'])

        # 4. Monsters: [B, 5, 128]
        emb_monsters = self.mon_enc(batch_dict['monsters'])

        # 5. Cards: [B, 280, 128]
        emb_cards = self.card_enc(batch_dict['cards'])

        # 6. Map: [B, 105, 128]
        emb_map = self.map_enc(batch_dict['map_nodes'])

        # [B, 1, 128] + [128] -> 自动广播
        emb_global = emb_global + self.type_embed(torch.tensor(self.TYPE_GLOBAL, device=emb_global.device))

        # Buffs (ID=1)
        emb_buffs = emb_buffs + self.type_embed(torch.tensor(self.TYPE_BUFF, device=emb_global.device))

        # Potions (ID=2)
        emb_potions = emb_potions + self.type_embed(torch.tensor(self.TYPE_POTION, device=emb_global.device))

        # Monsters (ID=3)
        emb_monsters = emb_monsters + self.type_embed(torch.tensor(self.TYPE_MONSTER, device=emb_global.device))

        # Cards (ID=4)
        emb_cards = emb_cards + self.type_embed(torch.tensor(self.TYPE_CARD, device=emb_global.device))

        # Map (ID=5)
        emb_map = emb_map + self.type_embed(torch.tensor(self.TYPE_MAP, device=emb_global.device))
        # ==============================================================
        # Step 2: 组装序列 (Sequence Assembly)
        # ==============================================================
        # 拼接顺序：Global | Buffs | Potions | Monsters | Cards | Map
        state_seq = torch.cat([
            emb_global,
            emb_buffs,
            emb_potions,
            emb_monsters,
            emb_cards,
            emb_map
        ], dim=1)
        # Total Seq Len ≈ 1 + 1 + 3 + 5 + 280 + 105 ≈ 395

        # ==============================================================
        # Step 3: 组装掩码 (Mask Assembly)
        # ==============================================================
        # Transformer 需要知道哪些 Token 是 Padding。
        # PyTorch 约定: True = Padding (忽略), False = Valid (保留)
        # 你的数据约定: 0 = Padding, 1 = Valid

        B = emb_global.shape[0]
        device = emb_global.device

        # Global 和 Buffs 永远有效 (全1)
        mask_global = torch.ones((B, 1), device=device)
        mask_buffs = torch.ones((B, 1), device=device)

        # 其他部分从 dict 取
        mask_potions = batch_dict['mask_potions']
        mask_monsters = batch_dict['mask_monsters']
        mask_cards = batch_dict['mask_cards']
        mask_map = batch_dict['mask_map']

        # 拼接 Mask (顺序必须与 state_seq 严格一致！)
        valid_mask = torch.cat([
            mask_global,
            mask_buffs,
            mask_potions,
            mask_monsters,
            mask_cards,
            mask_map
        ], dim=1)

        # **关键转换**: 1(Valid) -> False, 0(Padding) -> True
        padding_mask_state = (valid_mask == 0)

        # ==============================================================
        # Step 4: 思考与交互 (Transformer Processing)
        # ==============================================================
        # context_memory: [Batch, Seq_Len, 128]
        # 模型在这里根据 Global, Map 等信息，理解了当前的局势
        memory = self.state_encoder(state_seq, src_key_padding_mask=padding_mask_state)

        # ==============================================================
        # Step 5: 决策 (Choice Scoring)
        # ==============================================================
        # choices_emb: [Batch, N_Choices, 128]
        choices_emb = self.choice_enc(batch_dict['choices'])
        choices_emb = choices_emb + self.type_embed(torch.tensor(self.TYPE_CHOICE, device=choices_emb.device))

        batch_size = choices_emb.size(0)
        # 扩展 Value Token 到当前 Batch 大小: [B, 1, 128]
        val_token = self.value_query.expand(batch_size, -1, -1)
        decoder_input = torch.cat([val_token, choices_emb], dim=1)

        raw_mask = batch_dict['mask_choices']
        val_mask = torch.ones((batch_size, 1), device=raw_mask.device)
        # 拼接 Mask: [Batch, 1 + N_Choice]
        combined_mask = torch.cat([val_mask, raw_mask], dim=1)
        tgt_key_padding_mask = (combined_mask == 0)

        decoder_output = self.choice_decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_key_padding_mask=tgt_key_padding_mask, # 告诉 Decoder 哪些选项是空的
            memory_key_padding_mask=padding_mask_state # 告诉 Decoder 哪些状态是空的
        )


        # A. 提取 Value (取第 0 个 token)
        # [Batch, 1, 128] -> [Batch, 128]
        value_feat = decoder_output[:, 0, :]
        value = self.value_head(value_feat) # -> [Batch, 1]

        # B. 提取 Policy (取第 1 到最后)
        # [Batch, N_Choice, 128]
        policy_feat = decoder_output[:, 1:, :]
        logits = self.policy_head(policy_feat).squeeze(-1) # -> [Batch, N_Choice]

        # Mask 掉无效选项
        logits = logits.masked_fill(raw_mask == 0, -1e9)

        return logits,value



