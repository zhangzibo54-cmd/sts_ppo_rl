// observation_state.hpp
#pragma once // 防止重复包含

#include <vector>
#include <array>
#include <cstdint>
#include "sts/game/game_context.hpp"
#include "sts/combat/battle_context.hpp"
#include "sts/data_structure/fixed_list.hpp"
#include "sts/sim/game_action.hpp"
#include "sts/sim/search/action.hpp"
#include "sts/sim/search/battle_scum_searcher2.hpp"
#include "sts/sim/search/expert.hpp"
#include "sts/sim/search/action.hpp"
#include "sts/sim/game_action.hpp"  
#include <variant>
// 使用命名空间防止冲突
namespace sts {

// --- 常量定义 (最大容量) ---
constexpr int MAX_CARDS = 280;      // 覆盖手牌+抽牌+弃牌+消耗+牌组
constexpr int MAX_MONSTERS = 5;
constexpr int MAX_RELICS = 64;
constexpr int MAX_POTIONS = 6;
constexpr int PLAYER_BUFF_NUM = 87;  // 玩家Buff上限
constexpr int MONSTER_BUFF_NUM = 43; // 单个怪物Buff上限
constexpr int MAP_HEIGHT = 15; // 15层
constexpr int MAP_WIDTH = 7;   // 标准宽度为7
constexpr int MAX_MAP_NODES = MAP_HEIGHT * MAP_WIDTH; // 112 个节点
constexpr int MAX_CHOICES = 128;   // 标准宽度为7
constexpr int MAX_GLOBAL_FEATURES = 64; // 全局特征数量
constexpr int MAX_ACTION_MEMORY = 1; // 记录上一次动作

// --- 子结构 ---
struct MoveDamageInfo {
    float damage = 0;     // 基础伤害
    float hit_count = 1;  // 默认为1段攻击，这样 {10} 就等于 {10, 1}
};
struct CardData {
    float id;             // ID Embedding索引
    float  type;           // 0:Attack, 1:Skill 2:Ability type  3: Curse 4: Status 5: Invalid
    float  location;       // 关键：0:Hand, 1:Draw, 2:Discard 3:Exhaust 4:Deck 5:Stasis
    float damage;
    float block;// 暂时没有收集
    float special_data;       
    float current_cost;   // 动态费用
    float    is_upgraded;    // 是否升级
    float    is_exhaust;     // 固有属性是否消耗
    float    is_ethereal;    // 固有属性是否虚无
    float    has_self_retain; // 固有属性是否自我保留
    float    is_x_cost;    // 是否X费
};
struct PlayerBuffData {
    float layer_list[PLAYER_BUFF_NUM];     // 对应 PlayerStatus,player_buff_num包含了无效状态
    // 每个buff的层数是对应列表位置的数值
};
struct MonsterBuffData {
    float layer_list[MONSTER_BUFF_NUM]; // 对应 MonsterStatus
};

struct MonsterData {
    float id;             // ID Embedding索引
    float is_alive;      // 是否存活
    float hp;
    float max_hp;
    float  monster_moves_id;         // 意图 ID
    float attack_dmg;     // 意图伤害
    float  attack_times;   // 攻击段数
    float block;
    float isEscapingB;
    float halfDead;
    float escapeNext;
    MonsterBuffData buffs;
    float action_history[MAX_ACTION_MEMORY]; // 最近1次动作记录
};

struct RelicData {
    float id;             // ID Embedding索引
};

struct MapNodeData {
    // 1. 基础属性
    float room;            // M, ?, $, R, Elite, Boss... (Embedding)
    // 2. 坐标 (虽然索引隐含了坐标，但显式输入给神经网络会有帮助)
    float x;               // 0-6
    float y;               // 0-14
    
    // 3. 连接关系 (关键！)
    float edges[3];       
    
    float is_burned_Elite; // 是否为燃烧精
    float is_player_position; // 是否为玩家当前位置
};

struct ChoiceData {

    float type;//不传递给神经网络只是区分用的，在战斗和非战斗中有不同的type定义，
                //定义具体由actionType和rewardsActionType决定 / gc的potion 对应-1
    float source_idx;//直接读取不要传给神经网络，也不要硬写逻辑
    float target_idx;//这前三个信息不传给神经网络而是用于从神经网络输出映射回具体动作传给模拟器
    // 用于操作**已经在场上**的东西。
    // 这里的 index 对应 ObservationState 中数组的绝对下标。
    // -1 表示不相关。
    float reward_type_id_plus1;// include card reward, relic reward, potion reward, key reward
    float gc_idx1_plus1;//代表事件选择了什么东西
    float gc_idx2_plus1; // 这三个中的前两个是给神经网络看的，表示在game context中的idx位置，强烈要求idx2不传给神经网络

    float selected; // for multi // 这里要注意处理状态使得，来从一个多选中生成多个单选状态和动作
    float multi_select_confirm; // for multi select actions confirmation
    
    float is_end_turn;      // 是否为结束回合动作
    float is_skipping_battle_card_select; // 是否跳过战斗选牌动作
    
    CardData card;          // 指向 cards[] 数组 (Card to Upgrade / Remove / Transform)
    MonsterData monster;    // 指向 monsters[] 数组 (Target)
    float relic_id_plus1;   // 指向 relics[] 数组 (通常用于类似 Nunchaku 的互动)

    
    
    float use_potion_id;
    float potion_action; // 0:无动作，1:使用药水，2:丢弃药水  3.购买/获得药水
    //Potion::BLOOD_POTION (鲜血药水): 回复生命值。Potion::FRUIT_JUICE (果汁): 增加生命上限。Potion::ENTROPIC_BREW (混沌特调): 获得随机药水填满栏位
    //战斗药水可用查询在action.cpp的isValidPotion函数,非战斗就这三种


    // === 3. 字面量数据 (Literals -> For New/Static Things) ===
    // 用于**奖励、商店、事件**中出现的**新东西**。
    

    // B. 资源收益/消耗
    float  key_type;        // 钥匙相关 (0:None, 1:Emerald, 2:Sapphire, 3:Ruby)  r.sapphireKey ? 2 : (r.emeraldKey ? 1 : 3);
    float gold_gain;   // 金币收益,负数代表花钱

};

// --- 上帝类 (Flat Memory Layout) ---
struct ObservationState {
    union GlobalFeatures {
        // 方式 A: 作为一个数组访问 (方便 Python 读取 / memcpy)
        float as_array[MAX_GLOBAL_FEATURES]; 

        // 方式 B: 作为具体字段访问 (方便 C++ 填充逻辑)
        // 注意：这里必须保证内存对齐是紧凑的
        struct {
            float red_key;
            float blue_key;
            float green_key;

            float hp;          // 当前HP 
            float max_hp;      // MaxHP
            float gold_log;         // log1p(gold) - 神经网络喜欢 log 分布
            float floor;       // floor / 50.0
            
            float energy_current;  // 当前能量 
            float energy_max;
            float block;       // Block 
            
            float turn_count;             
            float cards_played;           // cardsPlayedThisTurn
            float attacks_played;         // attacksPlayedThisTurn
            float skills_played;          // skillsPlayedThisTurn
            float cards_discarded;        // cardsDiscardedThisTurn
            float timesDamagedThisCombat;

            // 橙色药丸 (Orange Pellets) 状态
            // 这是一个 Set，包含 Attack/Skill/Power。我们用位掩码(Bitmask)表示。
            // 0:无, 1:A, 2:S, 4:P, 3:A+S, 5:A+P, 6:S+P, 7:A+S+P
            float orange_pellets_mask;
            
            // 这些是特定 Buff 的内部计数器，单独列出有助于 AI 精细操作
            float combust_hp_loss;        // combustHpLoss (本场战斗已损失血量)
            float deva_energy;            // devaFormEnergyPerTurn (下回合回多少费)
            float echo_form_count;        // echoFormCardsDoubled (本回合触发了几次)
            float panache_count;          // panacheCounter (0-4)

            // 炸弹 (The Bomb)
            // 原数据是 {1=0, 2=0, 3=0}，表示不同倒计时的炸弹伤害累积
            // 我们可以拆分为三个变量，或者取最大值
            float bomb_damage_1;          // 倒计时1回合的炸弹伤害
            float bomb_damage_2;          // 倒计时2回合的炸弹伤害
            float bomb_damage_3;          // 倒计时3回合的炸弹伤害

            // 诅咒/状态牌统计
            float hand_normality;         // handNormalityCount (凡人/正常性)
            float hand_pain;              // handPainCount (疼痛)
            float hand_blood;             // handBloodCardCount (淤血/血管)
            float strike_count;           // strikeCount (完美打击流核心)

            

            // --- E. 遗物计数器 (Relic Counters) ---
            float happy_flower_count;     // 快乐花 (0-9)
            float incense_burner_count;   // 香炉 (0-5)
            float TheInk_count;          // 墨水 (0-9)
            float inserter_count;         // 注入器 (0-5)
            float nunchaku_count;         // 双节棍 (0-9)
            float pen_nib_count;          // 钢笔尖 (0-9)
            float sundial_count;          // 日晷
            float haveUsedNecronomiconThisTurn; // 本回合是否使用过死灵之书

            // --- 预留/其他 ---
            // 如果字段不足 20 个，需要手动填充 padding 
            // 确保 struct 的大小等于 float[20]
            float _pad[28]; // 填充字段，确保大小对齐
        } named; // 匿名结构体实6
        
        // C++ 构造函数：初始化清零
        GlobalFeatures() {
            for (int i = 0; i < MAX_GLOBAL_FEATURES; ++i) as_array[i] = 0.0f;
            static_assert(sizeof(GlobalFeatures::named) == sizeof(GlobalFeatures::as_array), 
              "Error: GlobalFeatures named struct size does not match array size! Check your padding.");
        }
    } global;
    // 2. 状态掩码,这些实际上也该放在global里面 (ScreenType, ClassType, Keys...)
    /*
    （
    战斗？战斗选卡？临时弃牌，选择升级？
    CODEX（战斗加抽牌堆），DISCOVERY，DUAL_WIELD双持，
    战斗烧牌（EXHAUST_MANY , 1）,EXHUME发掘，FORETHOUGHT，
    HEADBUTT（头槌），（HOLOGRAM / LIQUID_MEMORIES_POTION / 
    MEDITATE弃牌堆那会手牌），（NIGHTMARE复制手牌），
    秘密武器，全知，（从抽牌对拿牌），设置（放到抽牌堆0耗），
    战吼，回收，战斗保留？,选卡？删牌？变化牌？或者变化牌并升级？
    地图路径选择？奖励金币画面？商店？事件？，）,（one hot，V）
    */
    // 这些变量都需要embedding然后MLP处理
    float screen_type_id;
    float card_select_type_id;  //TRANSFORM_UPGRADE,UPGRADE,REMOVE,  DUPLICATE,
    float phase;

    float input_state_id;      //战斗内输入状态
    float card_select_task_id; // 选牌任务类型 (战斗中选牌，奖励选牌，商店买牌...)
    
    float lastRoom ;
    float curEvent ;
    float curRoom ;
    float character_id;
    float ascension;   // asc 
    float act;         // act

    PlayerBuffData  player_buffs;
    float   defect[60]; // 预留给未来的机器人的特定状态
    

    // 3. 卡牌实体 ，注意在战斗中我们转化为手牌/抽牌/弃牌/消耗token，在非战斗时只转化为牌组token
    float valid_card_count; // 当前实际有多少张卡，不给神经网络
    std::array<CardData, MAX_CARDS> all_cards;
    // 4. 怪物实体
    float monster_count; // 当前实际有多少个怪物，不给神经网络
    std::array<MonsterData, MAX_MONSTERS> monsters;

    // 5. 遗物实体
    float relic_count; // 当前实际有多少个遗物，不给神经网络
    std::array<RelicData, MAX_RELICS> relics;

    // 6. 药水实体

    float potion_count;  // 当前实际有多少个药水， 不给神经网络
    float potion_capacity; // 最大药水槽数量
    float potions[MAX_POTIONS];
    
    // 7. 地图节点实体
    float burned_Elite_position[2];// 记录燃烧精英的位置，-1表示没有
    float player_position[2]; // 记录玩家当前位置，-1表示未知
    std::array<std::array<MapNodeData, MAP_WIDTH>, MAP_HEIGHT> map_nodes; //只在gc考虑吗\
    std::array<std::array<MapNode, 7>, 15>
    // 8. 选择实体
    float choice_count; // 当前实际有多少个选择,不给神经网络
    // choices内的choice虽然不包含位置索引，但其所处的idx就是位置索引
    std::array<ChoiceData, MAX_CHOICES> choices; 
    std::array<std::array<int,16>, MAX_CHOICES> action_encoding_list; 
    float real_choice_idx;  //这个量记录了我们要模仿的agent的选择对应的在choices的idx

    // 我认为除了行动中的使用丢弃药水type 为8之外，和不给神经网络看的action type的idx是从0开始， 以及处理card和monster和potion这类0是invalid的类型之外，
    //其他实体的idx是从1开始（不包括选择）

    void reset() {
        std::memset(this, 0, sizeof(ObservationState));
    }


};

namespace search { class Action; enum class ActionType; }

struct ActionEntityResolver {
    int sourceIdx;
    int targetIdx;
    sts::search::ActionType actionType;

    // default constructor
    ActionEntityResolver() = default;
    // 构造函数：直接从 Action 或手动数据初始化
    ActionEntityResolver(const sts::search::Action& a);
    ActionEntityResolver(sts::search::ActionType type, int src, int tgt);

    // 核心功能 1：获取卡牌实体
    // 如果当前动作不涉及卡牌（如喝药），返回 nullptr
    CardInstance resolveCard(const BattleContext& bc) const;

    // 核心功能 2：获取目标怪物实体
    // 如果当前动作不需要目标或目标无效，返回 nullptr
    const Monster* resolveTargetMonster(const BattleContext& bc) const;
    
    // 核心功能 3：获取药水实体
    Potion resolvePotion(const BattleContext& bc) const;
    // 核心功能 4：判断是否为跳过选牌动作
    bool isSkipAction(const BattleContext& bc) const;
};

struct ObsMapper {
    // 1. ID 映射：把 Enum 转为 Embedding 安全的 ID (保证 > 0)
    static int16_t card(CardId id) {
        if (id == CardId::INVALID) return 0;
        return static_cast<int16_t>(id); 
    }
    
    static int16_t potion(Potion id) {
        if (id == Potion::INVALID || id == Potion::EMPTY_POTION_SLOT) return 0;
        return static_cast<int16_t>(id);
    }

    static int16_t monster(MonsterId id) {
        if (id == MonsterId::INVALID) return 0;
        return static_cast<int16_t>(id);
    }

    static int16_t relic(RelicId id) {
        if (id == RelicId::INVALID) return 0;
        return static_cast<int16_t>(id) + 1;
    }

    static int16_t rewardsType(sts::search::GameAction::RewardsActionType rt){
        return static_cast<int16_t>(rt) + 1;
    }
    static int16_t actionType(sts::search::ActionType at){
        return static_cast<int16_t>(at) + 1;
    }

    static int16_t screenType(ScreenState st){
        return static_cast<int16_t>(st); // no matter what, INVALID is 0
    }

    static int16_t use_discard_potion_type(){
        return 8; // discard potion action type is 8 
    }

    // 2. 索引映射：把 C++ 0-based index 转为 Network 1-based index
    static int8_t idx_plus1(int idx) {
        if (idx < 0) return 0; // -1 变成 0
        return static_cast<int8_t>(idx + 1);
    }
};

enum class PotionActionMode {
    INVALID = 0,
    USE,
    DISCARD,
    OBTAIN
};

void getLegalCardBattleAction(const BattleContext &bc, fixed_list<ActionEntityResolver, MAX_CHOICES> &actions); //[[id,idx,targetIdx]]
void getLegalPotionBattleAction(const BattleContext &bc, fixed_list<ActionEntityResolver, MAX_CHOICES> &actions); //[[id,idx,targetIdx]]
void getLegalEndTurnAction(const BattleContext &bc,fixed_list<ActionEntityResolver,sts::MAX_CHOICES> &actions);
void getCardSelectActions(const BattleContext &bc,fixed_list<ActionEntityResolver,sts::MAX_CHOICES> &actions);
//注意在模拟器调用的时候我们要先把神经网络的输出，根据其choices的idx位置，找到对应的choice,
//返回为battle 中的idx1，idx2的形式，然后再生成action执行
//但是在gc中需要生成game action和获取对应的神经网络可以看见的gc_idx1,gc_idx2位置

void fillCardData(ObservationState &Ob,const sts::BattleContext &bc);
void fillCardData(ObservationState &Ob,const sts::GameContext &gc);
void fillStateBattle(ObservationState &Ob,const GameContext &gc, const BattleContext &bc);
void fillStepOutOfCombat(ObservationState &Ob,const GameContext &gc);
void fillOneCardInstanceDataBattle(ObservationState &Ob,const CardInstance &c, CardData &cd, float location_code, float energy_available);
void fillOneCardDataGame(ObservationState &Ob,const sts::Card &c, CardData &cd);
int getUsablePotionNum(const std::array<Potion, 5> &potions);
void fillGlobalData(ObservationState &Ob,const GameContext &gc);
void fillGlobalBattleData(ObservationState &Ob,const BattleContext &bc);
void fillFromPlayerBuffData(ObservationState &Ob,const Player &p);
void fillFromMonsterBuffData(ObservationState &Ob,const Monster &m, MonsterBuffData &mos);
void fillOneMonsterData(ObservationState &Ob,const Monster &m, MonsterData &md,const BattleContext &bc);
void fillMapData(ObservationState &Ob,const GameContext &gc);
void fillChoicesFromGameActions(ObservationState &Ob,const GameContext &gc);
void fillAgentChoiceDataFromBattleActions(ObservationState &Ob,const BattleContext &bc, const search::Action &action);
void fillAgentChoiceDataFromGameActions(ObservationState &Ob,const GameContext &gc, const sts::search::GameAction &action);

void printMapDebug(ObservationState &Ob,const GameContext &gc);
void printDebugObservation(ObservationState &Ob,const BattleContext &bc);
void logStepOutOfCombat(const ObservationState &Obstate, 
                             const GameContext &gc, 
                             const search::GameAction &a);
using AnyAction = std::variant<search::Action, search::GameAction>;
void actionToEncode(const AnyAction &a, std::array<int,16> &encoding);

} // namespace sts
    