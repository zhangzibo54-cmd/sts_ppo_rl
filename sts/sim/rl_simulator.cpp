#include "sts/sim/rl_simulator.hpp"


// 在 RLSimulator 类内部或上方定义
#include <iostream>
#include <iomanip>
#ifdef STS_PY_BINDING
namespace py = pybind11;
#endif
namespace sts {

    // 辅助：将 C++ vector 转 numpy
    #ifdef STS_PY_BINDING
    template <typename T>
    py::array_t<T> vector_to_numpy(const std::vector<T>& vec, const std::vector<ssize_t>& shape) {
        py::array_t<T> result(shape);
        std::memcpy(result.request().ptr, vec.data(), vec.size() * sizeof(T));
        return result;
    }
    #endif


    void printMapInfo( GameContext &gc) {
        if (!gc.map) {
            std::cout << "[Map Debug] Map is NULL!\n";
            return;
        }

        int curX = gc.curMapNodeX;
        int curY = gc.curMapNodeY;
        std::cout << "\n========== MAP STRUCTURE DEBUG ==========\n";
        std::cout << "Current Pos: Floor " << gc.floorNum 
                << " (Y=" << curY << ", X=" << curX << ")\n";

        // 检查下一层 (Y+1)
        int nextY = curY + 1;
        if (nextY >= 15) { // 假设 15 是 Boss 层
            std::cout << "Next is BOSS.\n";
        } else {
            std::cout << "Available Paths to Next Floor (Y=" << nextY << "):\n";
            bool foundPath = false;
            
            // 遍历下一层的所有 7 个横向位置
            for (int x = 0; x < 7; ++x) {
                const auto &node = gc.map->nodes[nextY][x];
                
                // 检查连通性：如果这个节点把当前节点 (curX) 视为父节点，说明连通
                // sts_lightspeed 的 MapNode 通常有一个 parents 列表
                bool isConnected = false;
                for (int i = 0; i < node.parents.size(); ++i) {
                    if (node.parents[i] == curX) {
                        isConnected = true;
                        break;
                    }
                }

                if (isConnected) {
                    foundPath = true;
                    std::cout << "  -> Node X=" << x << " | Type: '" << node.getRoomSymbol() << "'";
                    
                    // 解释类型字符
                    switch(node.room) {
                        case Room::MONSTER: std::cout << " (Monster)"; break;
                        case Room::EVENT: std::cout << " (Unknown/Event)"; break;
                        case Room::SHOP: std::cout << " (Shop)"; break;
                        case Room::REST: std::cout << " (Rest)"; break;
                        case Room::TREASURE: std::cout << " (Treasure)"; break;
                        case Room::ELITE: std::cout << " (Elite)"; break;
                    }
                    std::cout << "\n";
                }
            }
            if (!foundPath) std::cout << "  (No connected paths found! Check map logic)\n";
        }
        std::cout << "=========================================\n" << std::endl;
    }
    void printDetailedDebug(GameContext &gc, BattleContext &bc, bool in_battle, const AnyAction &action) {
        // ================= Debug 打印开始 =================
        // 只有在出问题（比如收到警告）的时候打印，或者全程打印前几步
        // 这里为了查错，建议只要收到动作就打印核心信息
        
        std::cout << "[Step Debug] State: " << (gc.screenState == ScreenState::BATTLE ? "BATTLE" : "OUT_OF_COMBAT")
                << " | InBattle Flag: " << (in_battle ? "TRUE" : "FALSE");

        if (in_battle) {
            std::cout << " | Turn: " << bc.turn 
                    << " | Energy: " << bc.player.energy 
                    << " | Outcome: " << (int)bc.outcome; // 0=Undecided
        } else {
            std::cout << " | Floor: " << gc.floorNum 
                    << " | HP: " << gc.curHp
                    << " | MaxHP: " << gc.maxHp;
        }

        std::cout << "\n[Step Debug] Received Action Type: ";
        if (std::holds_alternative<search::Action>(action)) {
            auto &a = std::get<search::Action>(action);
            std::cout << "BATTLE_ACTION (Type: " << (int)a.getActionType() 
                    << ", Src: " << a.getSourceIdx() 
                    << ", Tgt: " << a.getTargetIdx() << ")";
            // 如果有 printDesc 函数更好：
            // std::cout << " Desc: "; a.printDesc(std::cout, bc);
        } else {
            auto &ga = std::get<search::GameAction>(action);
            std::cout << "GAME_ACTION (Type: " << (int)ga.getRewardsActionType() 
                    << ", Idx1: " << ga.getIdx1() << ")";
        }
        std::cout << std::endl;
        // ================= Debug 打印结束 =================
        std::cout << "\n========== DESYNC DEBUGGER ==========\n";
        std::cout << "SEED: " << gc.seed << "\n";
        std::cout << "FLOOR: " << gc.floorNum << " | ACT: " << gc.act << "\n";
        
        // 1. 打印屏幕状态
        std::string stateStr = "UNKNOWN";
        if (gc.screenState == ScreenState::BATTLE) stateStr = "BATTLE";
        else if (gc.screenState == ScreenState::EVENT_SCREEN) stateStr = "EVENT";
        else if (gc.screenState == ScreenState::MAP_SCREEN) stateStr = "MAP";
        else if (gc.screenState == ScreenState::REWARDS) stateStr = "REWARDS";
        std::cout << "SCREEN STATE: " << stateStr << "\n";

        // 2. 如果是事件，打印事件信息
        if (gc.screenState == ScreenState::EVENT_SCREEN || gc.screenState == ScreenState::BATTLE) {
            std::cout << "CURRENT EVENT ID: " << (int)gc.curEvent << " (Check 'events.hpp' for name)\n";
        }

        // 3. 如果在战斗中，打印怪物信息
        if (gc.screenState == ScreenState::BATTLE) {
            std::cout << "--- BATTLE INFO ---\n";
            std::cout << "InBattle Flag: " << (in_battle ? "TRUE" : "FALSE") << "\n";
            if (in_battle) {
                std::cout << "Turn: " << bc.turn << "\n";
                std::cout << "Monsters:\n";
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    const auto& m = bc.monsters.arr[i];
                    std::cout << "  [" << i << "] HP: " << m.curHp << "/" << m.maxHp ;
                }
                std::cout << "BC Outcome: " << (int)bc.outcome << " (0=Undecided, 1=PlayerDead, 2=Victory)\n";
            } else {
                std::cout << "BattleContext NOT initialized yet (Entering Battle).\n";
            }
        }

        // 4. 打印收到的动作详情
        std::cout << "--- RECEIVED ACTION ---\n";
        if (std::holds_alternative<search::Action>(action)) {
            const auto &a = std::get<search::Action>(action);
            std::cout << "TYPE: BATTLE_ACTION\n";
            std::cout << "ActionType: " << (int)a.getActionType() << "\n";
            // 如果能调用 printDesc 最好
            // a.printDesc(std::cout, bc); 
        } else {
            const auto &ga = std::get<search::GameAction>(action);
            std::cout << "TYPE: GAME_ACTION\n";
            std::cout << "RewardsActionType: " << (int)ga.getRewardsActionType() << " (0=Event/Map?)\n";
            std::cout << "Idx1: " << ga.getIdx1() << " | Idx2: " << ga.getIdx2() << "\n";
        }
        std::cout << "=====================================\n" << std::endl;
    }
    void printBattleState(const BattleContext& bc) {
        std::cout << "\n========== BATTLE STATE (Turn " << bc.turn << ") ==========\n";
        
        // 1. 打印玩家信息
        std::cout << "[PLAYER] " 
                << "HP: " << bc.player.curHp << "/" << bc.player.maxHp 
                << " |  Block: " << bc.player.block 
                << " |  Energy: " << bc.player.energy << "/" << bc.player.energyPerTurn 
                << std::endl;

        // 2. 打印怪物信息
        std::cout << "---------------- MONSTERS ----------------\n";
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto& m = bc.monsters.arr[i];
            
            // 只打印活着的怪物
            if (m.curHp > 0) {
                std::cout << "  [" << i << "] " << m.getName() 
                        << " | HP: " << m.curHp << "/" << m.maxHp 
                        << " | Block: " << m.block
                        <<"  | id:"<<static_cast<int>(m.id);
                
                // 尝试打印意图 (Intent) - 如果 sts_lightspeed 有暴露 intent 字段
                // 注意：具体字段名取决于版本，通常是 moveHistory 或 intent
                // 这里简单打印一下是否有意图
                // std::cout << " | Intent: " << (int)m.intent; 
                
                std::cout << std::endl;
            } else {
                std::cout << "  [" << i << "] (Dead)" << std::endl;
            }
        }

        // 3. 打印当前手牌 (可选项)
        std::cout << "---------------- HAND (Options) ----------------\n";
        if (bc.cards.cardsInHand == 0) {
            std::cout << "  (Empty Hand)\n";
        } else {
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                const auto& c = bc.cards.hand[i];
                std::cout << "  [" << i << "] " << c.getName() 
                        << " (Cost: " << c.costForTurn << ")"<<" id:"<<static_cast<int>(c.id);
                
                // 简单区分类型
                if (c.getType() == CardType::ATTACK) std::cout << " [ATK]";
                else if (c.getType() == CardType::SKILL) std::cout << " [SKILL]";
                else if (c.getType() == CardType::POWER) std::cout << " [POWER]";
                
                // 如果是指向性卡牌，提示
                if (c.requiresTarget()) std::cout << " -> Target Req.";
                
                std::cout << std::endl;
            }
        }
        
        // 4. 打印药水 (可选)
        // ...
        
        std::cout << "================================================\n";
    }
    
    AnyAction idxToBattleGameAction(std::array<int,16> action_encode){
        int action_type_plus1 = action_encode[0];
        int gc_type_plus1 = action_encode[3];
        if(action_type_plus1 != 0){
            int source_idx = action_encode[1];
            int target_idx = action_encode[2];
            if(source_idx == -1) source_idx = 0;
            if(target_idx == -1) target_idx = 0;
            return search::Action(static_cast<search::ActionType>(action_type_plus1 - 1), source_idx, target_idx);
        }
        else if( gc_type_plus1 != 0){
            int gc_idx1 = action_encode[4];
            int gc_idx2 = action_encode[5];
            if(gc_idx1 == -1) gc_idx1 = 0;
            if(gc_idx2 == -1) gc_idx2 = 0;
            if(gc_type_plus1 - 1 == ObsMapper::use_discard_potion_type()){
                std::uint32_t bits = 0;
                bits |= 0x80000000;
                bits |= (static_cast<std::uint32_t>(gc_idx1) & 0xFF);
                if(gc_idx2 >= 6){
                    bits |= 0x40000000;
                }
                return search::GameAction(bits);
            }
            return search::GameAction(static_cast<search::GameAction::RewardsActionType>(gc_type_plus1 - 1), gc_idx1, gc_idx2);
        }
        else{
            // multi card select
            fixed_list<int,10> selected_idxs;
            for(int i =6; i <16; ++i){
                if(action_encode[i] == 1){
                    selected_idxs.push_back(i -6);
                }
            }
            
            // multi select
            // we only support up to 10 cards selected
            std::uint32_t bits =0;
            for(int idx : selected_idxs){
                bits |= (1 << idx);
            }
            return search::Action(search::ActionType::MULTI_CARD_SELECT, bits);
           
        }
    }
    #ifdef STS_PY_BINDING
    py::dict RLSimulator::get_observation_dict() {
        fillObservationState();
        py::dict result;
        const auto& obs = this->obstate; // 方便引用

        // ============================================================
        // 1. 构建 Extended Global Feature (合并所有定长非序列数据)
        // ============================================================
        std::vector<float> global_vec;
        
        // A. 预留空间 (根据你的实际维度估算，减少 realloc)
        // 假设基础 global 是 64，defect 是 60，零散是 16, relic bag 180  = 320
        global_vec.reserve(500); 

        // B. [基础] 添加原本的 Global 数据 (vector 或 array)
        // 假设 obs.global.as_array 是一个 fixed array 或 vector
        for (float v : obs.global.as_array) {
            global_vec.push_back(v);
        }

        // C. [标量] 添加零散的 float 字段
        global_vec.push_back(obs.screen_type_id); // 64
        global_vec.push_back(obs.card_select_type_id); // 65
        global_vec.push_back(obs.phase); // 66
        global_vec.push_back(obs.input_state_id); // 67
        global_vec.push_back(obs.card_select_task_id); // 68

        global_vec.push_back(obs.lastRoom); // 69
        global_vec.push_back(obs.curEvent); // 70
        global_vec.push_back(obs.curRoom); // 71
        global_vec.push_back(obs.character_id); // 72
        global_vec.push_back(obs.ascension);// 73
        global_vec.push_back(obs.act);// 74

        global_vec.push_back(obs.potion_capacity);// 75

        // D. [小数组] 添加位置信息
        global_vec.push_back(obs.burned_Elite_position[0]);// 76
        global_vec.push_back(obs.burned_Elite_position[1]);// 77
        
        global_vec.push_back(obs.player_position[0]);// 78
        global_vec.push_back(obs.player_position[1]);// 79

        // E. [Defect 状态] (60维)
        for (int i = 0; i < sizeof(obs.defect)/sizeof(obs.defect[0]); ++i) {
            global_vec.push_back(obs.defect[i]); // 80~139
        }

        
        // F.  遗物词袋计数 (Relic Bag-of-Words)
        const int TOTAL_RELIC_COUNT = (int)RelicId::INVALID; // dim = 180

        // 准备一个全 0 向量
        std::vector<float> relic_counts(TOTAL_RELIC_COUNT, 0.0f);

        // 遍历当前拥有的遗物
        int r_count = std::min((int)obs.relic_count, MAX_RELICS);
        for(int i = 0; i < r_count; ++i) {
            int id = (int)obs.relics[i].id;
            // 只要 ID 合法，就 +1 (支持重复遗物如 Circlet)
            if (id >= 0 && id < TOTAL_RELIC_COUNT) {
                relic_counts[id] += 1.0f;
            }
        }

        // 3. 直接追加到 global_vec 末尾
        global_vec.insert(global_vec.end(), relic_counts.begin(), relic_counts.end());

        // 4. 返回
        result["global"] = vector_to_numpy(global_vec, {(ssize_t)global_vec.size()});


        // ============================================================
        // 2. Player Buffs (建议单独存，或者也拼到 Global 里)
        // ============================================================
        // 因为 Buffs 通常有特定的语义（层数），且维度较大（比如 87），
        // 把它独立出来，让网络单独用一个 MLP 提取特征通常效果更好。
        //，buff data 87,
        
        // 假设 obs.player_buffs.layer_list 是 float[PLAYER_BUFF_NUM]
        // 这里的 PLAYER_BUFF_NUM 需要是你代码里定义的常量
        std::vector<float> p_buffs_vec;
        for (float v : obs.player_buffs.layer_list) {
            p_buffs_vec.push_back(v);
        }
        result["player_buffs"] = vector_to_numpy(p_buffs_vec, {(ssize_t)p_buffs_vec.size()});


        // 1. 定义维度
        const int DIM_SCALARS = 11; // id, hp, max, block, move, dmg, times, esc, half, next, + is_alive
        const int DIM_BUFFS = MONSTER_BUFF_NUM;
        const int DIM_HISTORY = MAX_ACTION_MEMORY;
        const int MONSTER_FEAT_DIM = DIM_SCALARS + DIM_BUFFS + DIM_HISTORY;

        std::vector<float> mons_flat(MAX_MONSTERS * MONSTER_FEAT_DIM, 0.0f);
        std::vector<uint8_t> mons_mask(MAX_MONSTERS, 0); // 默认 False (Padding/无效)

        // 2. 遍历所有槽位 (0 到 MAX_MONSTERS)
        // 我们用 obs.monster_count 来决定 Mask 的边界
        int valid_count = std::min((int)obs.monster_count, MAX_MONSTERS);

        for(int i = 0; i < valid_count; ++i) {
            const auto& m = obs.monsters[i];
            
            // 【关键修正】：只要 i < monster_count，这个 Token 就是有效的！
            // 不管它死没死，只要它存在于列表中，就是 Valid Token。
            // Padding (Mask=False) 只针对 valid_count 之后的空槽位。
            
            mons_mask[i] = 1; // 标记为有效 Token

            int base = i * MONSTER_FEAT_DIM;
            int ptr = 0;

            // --- A. 填充标量 ---
            mons_flat[base + ptr++] = m.id; //i, 0
            mons_flat[base + ptr++] = (float)m.is_alive; // 1
            mons_flat[base + ptr++] = m.hp;// 2
            mons_flat[base + ptr++] = m.max_hp;// 3

            mons_flat[base + ptr++] = m.monster_moves_id;// 4
            mons_flat[base + ptr++] = m.attack_dmg;//5
            mons_flat[base + ptr++] = m.attack_times; //6
            mons_flat[base + ptr++] = m.block;  //7
            mons_flat[base + ptr++] = m.isEscapingB; //8
            mons_flat[base + ptr++] = m.halfDead; //9
            mons_flat[base + ptr++] = m.escapeNext; //10

            // --- B. 填充 Buffs ---
            for (int j = 0; j < MONSTER_BUFF_NUM; ++j) {
                mons_flat[base + ptr++] = m.buffs.layer_list[j]; //11 ~ 53
            }

            // --- C. 填充 History ---
            for (int j = 0; j < MAX_ACTION_MEMORY; ++j) {
                mons_flat[base + ptr++] = m.action_history[j]; //54 
            }
        }

        // 3. 此时：
        // 索引 0 ~ valid_count-1 的 mask 为 True (包含活怪和死怪)
        // 索引 valid_count ~ MAX_MONSTERS-1 的 mask 为 False (纯 Padding)

        result["monsters"] = vector_to_numpy(mons_flat, {MAX_MONSTERS, MONSTER_FEAT_DIM});
        result["mask_monsters"] = vector_to_numpy(mons_mask, {MAX_MONSTERS});

        // ============================================================
        // 4. Cards (所有卡牌扁平化存储 + 独立掩码)
        // ============================================================

        // 1. 定义维度
        const int CARD_FEAT_DIM = 12; 
        // 2. 准备容器 (Flat Float Vector + UInt8 Mask)
        // 大小: 280 * 12 = 3360 floats
        std::vector<float> cards_flat(MAX_CARDS * CARD_FEAT_DIM, 0.0f); 
        // 大小: 280 bytes (比 bool vector 快且安全)
        std::vector<uint8_t> cards_mask(MAX_CARDS, 0); // 默认 0 (Padding/无效)

        // 3. 确定有效卡牌数量
        // 假设 obs.valid_card_count 记录了当前所有区域(手牌/抽牌/弃牌等)的总卡数
        int valid_card_limit = std::min((int)obs.valid_card_count, MAX_CARDS);

        // 4. 遍历并填充
        for(int i = 0; i < valid_card_limit; ++i) {
            // 假设 obs.all_cards 是一个包含了所有位置卡牌的扁平列表
            // 或者是通过某种方式能索引到的
            const auto& c = obs.all_cards[i]; 

            int base = i * CARD_FEAT_DIM;
            int ptr = 0;

            // --- A. 类别特征 (Categorical) ---
            // 虽然是 float，但存的是 ID 索引
            cards_flat[base + ptr++] = c.id;        
            cards_flat[base + ptr++] = c.type;      
            cards_flat[base + ptr++] = c.location;  // 0:Hand, 1:Draw... 非常重要的特征

            // --- B. 数值特征 (Numerical) ---
            cards_flat[base + ptr++] = c.damage;
            cards_flat[base + ptr++] = c.block;
            cards_flat[base + ptr++] = c.special_data;
            cards_flat[base + ptr++] = c.current_cost;

            // --- C. 布尔特征 (Boolean Flags) ---
            // 0.0 或 1.0
            cards_flat[base + ptr++] = c.is_upgraded;
            cards_flat[base + ptr++] = c.is_exhaust;
            cards_flat[base + ptr++] = c.is_ethereal;
            cards_flat[base + ptr++] = c.has_self_retain;
            cards_flat[base + ptr++] = c.is_x_cost;

            // --- D. 设置 Mask ---
            cards_mask[i] = 1; // 标记为有效
        }

        // 5. 转 Numpy
        result["cards"] = vector_to_numpy(cards_flat, {MAX_CARDS, CARD_FEAT_DIM});
        result["mask_cards"] = vector_to_numpy(cards_mask, {MAX_CARDS});

        // 1. 定义维度：药水只有 ID 一个特征
        const int POTION_FEAT_DIM = 1; 

        // 2. 准备容器
        // Data: [MAX_POTIONS, 1] -> Flat
        std::vector<float> potions_flat(MAX_POTIONS * POTION_FEAT_DIM, 0.0f);
        // Mask: [MAX_POTIONS] -> Uint8
        std::vector<uint8_t> potions_mask(MAX_POTIONS, 0); // 默认 0 (无效/空槽位)

        // 3. 获取有效药水数量
        // 假设 obs.potions 数组的前 potion_count 个元素是有效的
        int valid_p_count = std::min((int)obs.potion_count, MAX_POTIONS);

        // 4. 遍历并填充
        for(int i = 0; i < valid_p_count; ++i) {
            // 获取药水 ID
            float p_id = obs.potions[i];
            
            // 填充 Data
            potions_flat[i] = p_id; 

            // 填充 Mask
            potions_mask[i] = 1; // 标记为有效 Token
        }

        // 5. 转 Numpy 并存入字典
        // Shape: [MAX_POTIONS, 1]
        result["potions"] = vector_to_numpy(potions_flat, {MAX_POTIONS, POTION_FEAT_DIM});
        // Shape: [MAX_POTIONS]
        result["mask_potions"] = vector_to_numpy(potions_mask, {MAX_POTIONS});
        
        //地图
        // 1. 定义常量
        const int MAP_H = MAP_HEIGHT;
        const int MAP_W = MAP_WIDTH;
        const int TOTAL_MAP_NODES = MAP_H * MAP_W; // 105
        const int MAP_NODE_DIM = 8; // room, x, y, edge1, edge2, edge3, burned, player

        // 2. 准备容器
        std::vector<float> map_flat(TOTAL_MAP_NODES * MAP_NODE_DIM, 0.0f);
        std::vector<uint8_t> map_mask(TOTAL_MAP_NODES, 0); // 默认 0 (无效/虚空)

        // 3. 遍历二维数组并拍扁
        for (int y = 0; y < MAP_H; ++y) {
            for (int x = 0; x < MAP_W; ++x) {
                // 获取当前节点数据
                // 注意：C++ 中 map_nodes[y][x] 的访问方式
                const auto& node = obs.map_nodes[y][x]; 
                
                // --- 核心判断：这个格子是真的有节点，还是空气？---
                // 通常用 room 类型判断。假设 room == -1 或 0 代表无节点 (None)
                // 你需要根据你的游戏逻辑修改这个判断条件！
                bool is_valid_node = ((uint8_t)node.room < (uint8_t)Room::NONE); 

                if (is_valid_node) {
                    // 计算在一维数组中的索引 (Row-Major)
                    int flat_idx = y * MAP_W + x;
                    int base = flat_idx * MAP_NODE_DIM;
                    int ptr = 0;

                    // --- A. 基础属性 ---
                    map_flat[base + ptr++] = node.room; // Embedding ID
                    map_flat[base + ptr++] = node.x;    // Coordinate Embedding
                    map_flat[base + ptr++] = node.y;    // Coordinate Embedding

                    // --- B. 连接关系 (Edges) ---
                    // 这里非常关键：神经网络需要知道它连向谁
                    map_flat[base + ptr++] = node.edges[0];
                    map_flat[base + ptr++] = node.edges[1];
                    map_flat[base + ptr++] = node.edges[2];

                    // --- C. 状态标记 ---
                    map_flat[base + ptr++] = node.is_burned_Elite;
                    map_flat[base + ptr++] = node.is_player_position;

                    // --- D. 设置 Mask ---
                    map_mask[flat_idx] = 1; // 标记为有效节点
                }
            }
        }

        // 4. 转 Numpy
        // Shape: [105, 8]
        result["map_nodes"] = vector_to_numpy(map_flat, {TOTAL_MAP_NODES, MAP_NODE_DIM});
        // Shape: [105]
        result["mask_map"] = vector_to_numpy(map_mask, {TOTAL_MAP_NODES});

        // ============================================================
        // 8. Choices (The "Union" Token)
        // ============================================================

        // --- 维度定义 ---
        // 1. Meta (6)
        const int CHOICE_META_OFFSET = 0;
        const int DIM_CHOICE_META = 6; 

        // 2. Card (12) - 复用之前的常量
        const int CHOICE_CARD_OFFSET = CHOICE_META_OFFSET + DIM_CHOICE_META;
        const int DIM_CHOICE_CARD = CARD_FEAT_DIM; // 12

        // 3. Monster (55) - 复用之前的常量
        const int CHOICE_MON_OFFSET = CHOICE_CARD_OFFSET + DIM_CHOICE_CARD;
        const int DIM_CHOICE_MON = MONSTER_FEAT_DIM; // 55 (Scalar+Buffs+History)

        // 4. Resources (5)
        const int CHOICE_RES_OFFSET = CHOICE_MON_OFFSET + DIM_CHOICE_MON;
        const int DIM_CHOICE_RES = 5;

        // 总维度
        const int CHOICE_FULL_DIM = DIM_CHOICE_META + DIM_CHOICE_CARD + DIM_CHOICE_MON + DIM_CHOICE_RES;

        // --- 准备容器 ---
        std::vector<float> choices_flat(MAX_CHOICES * CHOICE_FULL_DIM, 0.0f);
        std::vector<uint8_t> choices_mask(MAX_CHOICES, 0); // Mask

        int valid_choices = std::min((int)obs.choice_count, MAX_CHOICES);

        for(int i = 0; i < valid_choices; ++i) {
            const auto& c = obs.choices[i];
            int base = i * CHOICE_FULL_DIM;
            
            // ================= A. Meta Info =================
            int ptr = base + CHOICE_META_OFFSET;
            choices_flat[ptr++] = c.reward_type_id_plus1;
            choices_flat[ptr++] = c.gc_idx1_plus1;
            choices_flat[ptr++] = c.selected;
            choices_flat[ptr++] = c.multi_select_confirm;
            choices_flat[ptr++] = c.is_end_turn;
            choices_flat[ptr++] = c.is_skipping_battle_card_select;

            // ================= B. Card Data =================
            // 即使不是卡牌选项，这里填 0 也没关系
            ptr = base + CHOICE_CARD_OFFSET;
            // 直接把 CardData 的字段填进去 (逻辑同 Cards Token)
            choices_flat[ptr++] = c.card.id;
            choices_flat[ptr++] = c.card.type;
            choices_flat[ptr++] = c.card.location;
            choices_flat[ptr++] = c.card.damage;
            choices_flat[ptr++] = c.card.block;
            choices_flat[ptr++] = c.card.special_data;
            choices_flat[ptr++] = c.card.current_cost;
            choices_flat[ptr++] = c.card.is_upgraded;
            choices_flat[ptr++] = c.card.is_exhaust;
            choices_flat[ptr++] = c.card.is_ethereal;
            choices_flat[ptr++] = c.card.has_self_retain;
            choices_flat[ptr++] = c.card.is_x_cost;

            // ================= C. Monster Data =================
            // 逻辑同 Monster Token (Flatten everything)
            ptr = base + CHOICE_MON_OFFSET;
            // 1. Scalars
            choices_flat[ptr++] = c.monster.id;
            choices_flat[ptr++] = (float)c.monster.is_alive; // is_alive 作为特征
            choices_flat[ptr++] = c.monster.hp;
            choices_flat[ptr++] = c.monster.max_hp;
            choices_flat[ptr++] = c.monster.monster_moves_id;
            choices_flat[ptr++] = c.monster.attack_dmg;
            choices_flat[ptr++] = c.monster.attack_times;
            choices_flat[ptr++] = c.monster.block;
            choices_flat[ptr++] = c.monster.isEscapingB;
            choices_flat[ptr++] = c.monster.halfDead;
            choices_flat[ptr++] = c.monster.escapeNext;
            
            // 2. Buffs
            for(int b=0; b<MONSTER_BUFF_NUM; ++b) choices_flat[ptr++] = c.monster.buffs.layer_list[b];
            
            // 3. History
            for(int h=0; h<MAX_ACTION_MEMORY; ++h) choices_flat[ptr++] = c.monster.action_history[h];

            // ================= D. Resources =================
            ptr = base + CHOICE_RES_OFFSET;
            choices_flat[ptr++] = c.relic_id_plus1;
            choices_flat[ptr++] = c.use_potion_id;
            choices_flat[ptr++] = c.potion_action;
            choices_flat[ptr++] = c.key_type;
            choices_flat[ptr++] = c.gold_gain;

            // ================= Mask =================
            choices_mask[i] = 1;
        }

        // 存入 Input Dict
        result["choices"] = vector_to_numpy(choices_flat, {MAX_CHOICES, CHOICE_FULL_DIM});
        result["mask_choices"] = vector_to_numpy(choices_mask, {MAX_CHOICES});

        // 【关键】将 Label (真实选择) 单独存，用于计算 Loss
        // 这是一个 Scalar (int)，不是输入特征
        result["real_choice_idx"] = obs.real_choice_idx;


        return result;
    }
    #endif

    void RLSimulator::fillObservationState() {
        GameContext &gc = *currentGc_ptr;
        if(gc.outcome != GameOutcome::UNDECIDED){
            return;
        }
        if (gc.screenState == ScreenState::BATTLE) {
            // 战斗状态：填充 bc 信息
            sts::fillStateBattle(obstate, gc, bc);
        } else {
            // 非战斗状态：填充 gc 信息
            sts::fillStepOutOfCombat(obstate, gc);
        }
    }
    void RLSimulator::collect_data(std::array<int,16> action_encode){
        GameContext &gc = *currentGc_ptr;
        fillObservationState();
        AnyAction action = idxToBattleGameAction(action_encode);
        if(std::holds_alternative<search::GameAction>(action)){
            fillAgentChoiceDataFromGameActions(obstate, gc ,std::get<search::GameAction>(action));
        }
        else{
            fillAgentChoiceDataFromBattleActions(obstate, bc, std::get<search::Action>(action));
        }
    }
    std::pair<float, bool> RLSimulator::step(std::array<int,16> action_encode){
        AnyAction action = idxToBattleGameAction(action_encode);
        float reward = 0.0f;
        bool done = false;
        GameContext &gc = *currentGc_ptr;

        
        
        // if(gc.outcome != GameOutcome::UNDECIDED){
        //     return {0.0f, true};
        // }
        if(gc.screenState == ScreenState::BATTLE){
            // printf("in battle step\n");
            //check firstly enter or exit battle
            if(gc.screenState == ScreenState::BATTLE and !in_battle){
                in_battle = true;
                bc = BattleContext();
                bc.init(gc);
            }

            if (std::holds_alternative<search::Action>(action)) {
                // printBattleState(bc);
                // std::get<search::Action>(action).printDesc(std::cout, bc); printf("\n");
                // printf("\n player energy before action: %d\n", bc.player.energy);
                // for (const auto& card : bc.cards.hand) {
                //     printf("Hand card: %d", card.id);
                //     printf("  card name : %s  ", cardNames[static_cast<int>(card.id)]);
                // }
                // printf("player hp before action: %d\n", bc.player.curHp);
                std::get<search::Action>(action).execute(bc);
                // printf("\n monster number: %d\n", bc.monsters.monsterCount);
                // for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                //     const auto& m = bc.monsters.arr[i];
                //     printf("monster id: %d, hp: %d, block: %d\n", m.id, m.curHp, m.block);
                // }

                // printf("\n Action executed: %d\n", std::get<search::Action>(action).getActionType());
                // printf("player energy after action: %d\n", bc.player.energy);
                // for (const auto& card : bc.cards.hand) {
                //     printf("Hand card: %d", card.id);
                //     printf("  card name : %s  ", cardNames[static_cast<int>(card.id)]);
                // }
                // printf("player hp after action: %d\n", bc.player.curHp);
            } else {
                std::cerr << "Warning: GameAction received during Battle" << std::endl;
            }


            if(in_battle and bc.outcome != Outcome::UNDECIDED){
                in_battle = false;
                bc.exitBattle(gc);
            }
        }
        else{
            if (std::holds_alternative<search::GameAction>(action)) {
                // printDetailedDebug(gc, bc, in_battle, action);
                // std::get<search::GameAction>(action).printDesc(std::cout, gc); printf("\n");
                std::get<search::GameAction>(action).execute(gc);
                // printMapInfo(*currentGc_ptr);
            } else {
                std::cerr << "Warning: Action received outside Battle" << std::endl;
            }
        }
        // enter the battle directly if there is a battle after the operator
        if(gc.screenState == ScreenState::BATTLE and !in_battle){
                in_battle = true;
                bc = BattleContext();
                bc.init(gc);
            }

        // compute reward and done
        if(gc.outcome != GameOutcome::UNDECIDED ){
            printf("game over \n");
            // currentGc_ptr = nullptr;
            if(gc.curHp > 0){
                reward = 1.0f;
            }
            return {reward, true};
        }else{
            done = false;
            return {reward, done};
        }
    } 

    std::pair<float,bool> RLSimulator::step_by_idx(int idx){
        // printf("Action idx: %d\n by step by idx func", idx);
        std::array<int,16> action_encode;
        const auto& obs = this->obstate;
        action_encode = obs.action_encoding_list[idx];
        auto gc = *currentGc_ptr;
        
        std::pair<float, bool> reward_done = step(action_encode);

        return reward_done;
    }
    
    void printRewardAndMap(GameContext& gc,ObservationState obs,int idx){
        
        if(gc.screenState == ScreenState::MAP_SCREEN){
            std::cout<<"\n Map Screen: \n";
            printMapInfo(gc);
            std::cout << "Action Encoding for idx " << idx << ": [";
            auto action_encode_list = obs.action_encoding_list;
            int choice_count = static_cast<int>(obs.choice_count);
            for (size_t i = 0; i < choice_count; ++i) {
                std::cout << "idx " << i << ": [";
                for (size_t j = 0; j < action_encode_list[i].size(); ++j) {
                    std::cout << action_encode_list[i][j];
                    if (j < action_encode_list[i].size() - 1) std::cout << ", ";
                }   
                std::cout << "]";
                if(i == idx){
                    std::cout << "  <-- Selected Action";
                }
                std::cout << "\n";
                }
        }
        if(gc.screenState == ScreenState::REWARDS){
            std::cout << "\n Rewards Details:\n";
            auto rewards = gc.info.rewardsContainer;
             for (int i = 0; i < rewards.cardRewardCount; ++i) {
                const auto& card_list = rewards.cardRewards[i];
                for (auto& card : card_list) {
                std::cout << "Card Reward [" << i << "]: ID=" << card.id 
                        << " Name=" << cardNames[static_cast<int>(card.id)]
                        << "\n";
                }
            }
            printf("gold reward number: %d\n", rewards.goldRewardCount);
            printf("relic reward number: %d\n", rewards.relicCount);
            printf("potion reward number: %d\n", rewards.potionCount);
            std::cout << " Rewards Screen: \n";
            std::cout << "Action Encoding for idx " << idx << ": [";
            auto action_encode_list = obs.action_encoding_list;
            int choice_count = static_cast<int>(obs.choice_count);
            for (size_t i = 0; i < choice_count; ++i) {
                std::cout << "idx " << i << ": [";
                for (size_t j = 0; j < action_encode_list[i].size(); ++j) {
                    std::cout << action_encode_list[i][j];
                    if (j < action_encode_list[i].size() - 1) std::cout << ", ";
                }   
                std::cout << "]";
                if(i == idx){
                    std::cout << "  <-- Selected Action";
                }
                std::cout << "\n";
                }
        }   
    }

    void RLSimulator::reset(std::uint64_t new_seed, CharacterClass cc = CharacterClass::IRONCLAD, int8_t ascension = 0){
        if (currentGc_ptr) {
            delete currentGc_ptr;
        }
        currentGc_ptr = new GameContext(cc, new_seed, ascension);
        bc = BattleContext();
        obstate = ObservationState();
        in_battle = false;
        last_hp = static_cast<float>(currentGc_ptr->curHp);
        last_floor = static_cast<float>(currentGc_ptr->floorNum);
        last_gold = static_cast<float>(currentGc_ptr->gold);
    };
    
    
} // namespace sts
