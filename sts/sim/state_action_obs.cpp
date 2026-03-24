#include <iostream>
#include <vector>

// 1. 核心状态库
#include "sts/sim/state_action_obs.hpp"
#include "sts/game/game_context.hpp"
#include "sts/combat/battle_context.hpp"
#include "sts/sim/search/battle_scum_searcher2.hpp"
#include "sts/sim/search/expert.hpp"
#include "sts/sim/search/action.hpp"
// 2. 常量定义 (根据你的截图修正)
#include "sts/constants/card_ids.hpp"      // 卡牌 ID
#include "sts/constants/monster_ids.hpp"   // 怪物 ID (修正点)
#include "sts/constants/potions.hpp"       // 药水 ID

#include <sts/sim/agents/scum_search_agent3.hpp>

#include <sts/sim/search/expert.hpp>
#include <sts/game/misc.hpp>
#include <sts/common/print_helpers.hpp>
#include <sts/sim/search/battle_scum_searcher2.hpp>
#include <sts/sim/game_action.hpp>
#include <sts/sim/state_action_obs.hpp>

#include <cstring> // for std::memset
#include <algorithm> // for std::max
#include <iostream>

#include <cmath>


namespace sts {

ActionEntityResolver::ActionEntityResolver(const search::Action& a) 
    : sourceIdx(a.getSourceIdx())
    , targetIdx(a.getTargetIdx())
    , actionType(a.getActionType()) 
{}

ActionEntityResolver::ActionEntityResolver(search::ActionType type, int src, int tgt)
    : sourceIdx(src), targetIdx(tgt), actionType(type) 
{}

bool ActionEntityResolver::isSkipAction(const BattleContext& bc) const {
    if (actionType != search::ActionType::SINGLE_CARD_SELECT) {
        return false;
    }

    const auto& task = bc.cardSelectInfo.cardSelectTask;

    switch (task) {
        // 尼利抄本：前 3 张是卡，第 4 张 (idx=3) 是跳过
        case CardSelectTask::CODEX:
            return sourceIdx == 3;

        // 如果未来有歌唱碗 (Singing Bowl) 的逻辑，也是在这里判断
        // case CardSelectTask::SINGING_BOWL:
        //    return sourceIdx == 3; // 假设

        default:
            return false;
    }
}

void getLegalCardBattleAction(const BattleContext &bc,fixed_list<ActionEntityResolver,MAX_CHOICES> &actions) {
    if (!bc.isCardPlayAllowed()||bc.inputState != InputState::PLAYER_NORMAL) {
        return;
    }

    for (int handIdx = 0; handIdx < bc.cards.cardsInHand; ++handIdx) {
        const auto &c = bc.cards.hand[handIdx];
        if(c.getId() == CardId::INVALID){
            continue;
        }
        if (!c.canUseOnAnyTarget(bc)) {
            continue;
        }
        else{
            if (c.requiresTarget()) {
                for (int tIdx = bc.monsters.monsterCount-1; tIdx >= 0; --tIdx) {
                    if (!bc.monsters.arr[tIdx].isTargetable() or bc.monsters.arr[tIdx].curHp <= 0) {
                        continue;
                    }else{
                        actions.push_back(ActionEntityResolver(search::ActionType::CARD, handIdx, tIdx));
                    }
                }
            } else {
                actions.push_back(ActionEntityResolver(search::ActionType::CARD, handIdx,-1));
            }
        }
    }

}

void getLegalPotionBattleAction(const BattleContext &bc,fixed_list<ActionEntityResolver,MAX_CHOICES> &actions) {
    // if (!bc.isCardPlayAllowed()||bc.inputState != InputState::PLAYER_NORMAL) {
    //     return;
    // }
    if (bc.inputState != InputState::PLAYER_NORMAL) {
        return;
    }
    const auto hasValidTarget = bc.monsters.getTargetableCount() > 0;

    int foundPotions = 0;
    for (int pIdx = 0; pIdx < bc.potionCapacity; ++pIdx) {

        const auto p = bc.potions[pIdx];
        if (p == Potion::EMPTY_POTION_SLOT|| p == Potion::INVALID) {
            continue;
        }
        ++foundPotions;
        // 任何存在的药水都可以被丢弃
        // 我们约定 targetIdx > 5 (比如 6) 代表丢弃动作
        if (actions.size() < MAX_CHOICES) {
            actions.push_back(ActionEntityResolver(search::ActionType::POTION, pIdx, 6)); 
        }
        // fairy potions cannot be used directly
        // TODO: smoke bombs are also not implemented lol
        if (p == Potion::FAIRY_POTION || p == Potion::SMOKE_BOMB) {
            continue;
        }
        
        // if the potion requires a valid target and there are none, it cannot be used
        if (potionRequiresTarget(p) && !hasValidTarget) {
            continue;
        }

        // otherwise enumerate all valid ways to use the potion
        if (!potionRequiresTarget(p)) {
            // non-targeted potions have one use action
            actions.push_back(ActionEntityResolver(search::ActionType::POTION, pIdx,-1));
        } else {
            // targeted potions have one use action per valid monster target
            for (int tIdx = 0; tIdx < bc.monsters.monsterCount; ++tIdx) {
                if (bc.monsters.arr[tIdx].isTargetable() && bc.monsters.arr[tIdx].curHp > 0) {
                    actions.push_back(ActionEntityResolver(search::ActionType::POTION, pIdx, tIdx));
                }
            }
        }
    }
}



void getLegalEndTurnAction(const BattleContext &bc,fixed_list<ActionEntityResolver,MAX_CHOICES> &actions) {
    if (bc.inputState == InputState::PLAYER_NORMAL) {
        actions.push_back(ActionEntityResolver(search::ActionType::END_TURN,-1,-1));
    }
}



void getCardSelectActions(const BattleContext &bc, fixed_list<ActionEntityResolver, MAX_CHOICES> &actions) {
    // 只有在选卡界面才执行
    if (bc.inputState == InputState::PLAYER_NORMAL) {
        return;
    }

    // ============================================================
    // 辅助 Lambda：通用遍历器
    // 参数：
    // count: 遍历的数量 (比如手牌数、弃牌堆大小)
    // predicate: 过滤条件函数，返回 true 则生成动作
    // ============================================================
    auto addValidOptions = [&](int count, const std::function<bool(int)> &predicate) {
        for (int i = 0; i < count; ++i) {
            if (predicate(i)) {
                if (actions.size() < MAX_CHOICES) {
                    // 生成 SINGLE_CARD_SELECT 动作
                    // sourceIdx = i (选项索引), targetIdx = -1 (无目标)
                    actions.push_back(ActionEntityResolver(search::ActionType::SINGLE_CARD_SELECT, i, -1));
                }
            }
        }
    };
    
    // ============================================================
    // 核心 Switch：根据任务类型分发逻辑
    // ============================================================
    switch (bc.cardSelectInfo.cardSelectTask) {

        // ----------------------------------------------------
        // Group A: 从手牌中选择 (Hand)
        // ----------------------------------------------------
        
        // 武装 (Armaments): 只能选可升级的牌
        case CardSelectTask::ARMAMENTS:
            addValidOptions(bc.cards.cardsInHand, [&](int i) {
                return bc.cards.hand[i].canUpgrade();
            });
            break;

        // 双发 (Dual Wield): 只能选攻击或能力牌
        case CardSelectTask::DUAL_WIELD:
            addValidOptions(bc.cards.cardsInHand, [&](int i) {
                const auto type = bc.cards.hand[i].getType();
                return type == CardType::POWER || type == CardType::ATTACK;
            });
            break;

        // 简单手牌选择 (无限制)
        case CardSelectTask::EXHAUST_ONE: // 消耗一张
        case CardSelectTask::FORETHOUGHT: // 预谋
        case CardSelectTask::WARCRY:      // 战吼
        case CardSelectTask::NIGHTMARE:   // 噩梦 (补全)
        case CardSelectTask::RECYCLE:     // 回收 (补全)
        case CardSelectTask::SETUP:       // 部署 (补全)
            addValidOptions(bc.cards.cardsInHand, [&](int i) { return true; });
            break;


        // ----------------------------------------------------
        // Group B: 从弃牌堆选择 (Discard Pile)
        // ----------------------------------------------------
        
        // 头槌, 液态记忆, 全息影像, 冥想
        case CardSelectTask::HEADBUTT:
        case CardSelectTask::LIQUID_MEMORIES_POTION:
        case CardSelectTask::HOLOGRAM: // (补全)
        case CardSelectTask::MEDITATE: // (补全)
            addValidOptions(bc.cards.discardPile.size(), [&](int i) { return true; });
            break;


        // ----------------------------------------------------
        // Group C: 从抽牌堆选择 (Draw Pile)
        // ----------------------------------------------------

        // 秘密技术 (Secret Technique): 只能选技能牌
        case CardSelectTask::SECRET_TECHNIQUE:
            addValidOptions(bc.cards.drawPile.size(), [&](int i) {
                return bc.cards.drawPile[i].getType() == CardType::SKILL;
            });
            break;

        // 秘密武器 (Secret Weapon): 只能选攻击牌
        case CardSelectTask::SECRET_WEAPON:
            addValidOptions(bc.cards.drawPile.size(), [&](int i) {
                return bc.cards.drawPile[i].getType() == CardType::ATTACK;
            });
            break;

        // 求索 (Seek): 任意牌 (补全)
        case CardSelectTask::SEEK:
            addValidOptions(bc.cards.drawPile.size(), [&](int i) { return true; });
            break;


        // ----------------------------------------------------
        // Group D: 从消耗堆选择 (Exhaust Pile)
        // ----------------------------------------------------

        // 发掘 (Exhume): 不能选被消耗的“发掘”自己
        case CardSelectTask::EXHUME:
            addValidOptions(bc.cards.exhaustPile.size(), [&](int i) {
                return bc.cards.exhaustPile[i].getId() != CardId::EXHUME;
            });
            break;


        // ----------------------------------------------------
        // Group E: 特殊固定选项 (Discovery / Codex)
        // ----------------------------------------------------

        // 尼利抄本 (Codex): 3张牌 + 1个跳过(idx=3)
        case CardSelectTask::CODEX:
            for (int i = 0; i < 4; ++i) { 
                if (actions.size() < MAX_CHOICES) {
                    actions.push_back(ActionEntityResolver(search::ActionType::SINGLE_CARD_SELECT, i, -1));
                }
            }
            break;

        // 发现 (Discovery): 固定 3 张牌
        case CardSelectTask::DISCOVERY:
            for (int i = 0; i < 3; ++i) {
                if (actions.size() < MAX_CHOICES) {
                    actions.push_back(ActionEntityResolver(search::ActionType::SINGLE_CARD_SELECT, i, -1));
                }
            }
            break;


        // ----------------------------------------------------
        // Group F: 多选 (Multi-Select) - 复杂情况
        // ----------------------------------------------------
        
        case CardSelectTask::EXHAUST_MANY:
        case CardSelectTask::GAMBLE:
            {
                for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                    if (actions.size() < MAX_CHOICES) {
                        // 借用 SINGLE_CARD_SELECT 类型，标记 sourceIdx = i
                        actions.push_back(ActionEntityResolver(search::ActionType::SINGLE_CARD_SELECT, i, -1));
                    }
                }

                // 2. 生成 1 个“确认”动作
                // 同样，这个动作在 Python 端拦截后，会负责把 mask 打包成模拟器认识的位掩码
                if (actions.size() < MAX_CHOICES) {
                    // 借用 MULTI_CARD_SELECT 类型，但 sourceIdx = 0 作为特殊的 Confirm 信号
                    actions.push_back(ActionEntityResolver(search::ActionType::MULTI_CARD_SELECT, 0, -1));
                }
                break;
            }

        default:
            break;
    }
}



CardInstance ActionEntityResolver::resolveCard(const BattleContext& bc) const {
    
     // 1. 战斗中打牌 (Play Card)
    if (actionType == search::ActionType::CARD) {
        if (sourceIdx >= 0 && sourceIdx < bc.cards.cardsInHand) {
            return bc.cards.hand[sourceIdx]; // 发生一次拷贝，安全
        }
    }

    // 2. 选牌界面 (Card Select)
    if (isSkipAction(bc)) {
            return CardInstance(CardId::INVALID);
    }
    if (actionType == search::ActionType::SINGLE_CARD_SELECT) {
        const auto& task = bc.cardSelectInfo.cardSelectTask;

        // --- 情况 A: 实体已存在于某个堆中 (直接拷贝) ---
        switch (task) {
            case CardSelectTask::ARMAMENTS:
            case CardSelectTask::EXHAUST_ONE:
            case CardSelectTask::WARCRY:
            case CardSelectTask::FORETHOUGHT:
            case CardSelectTask::DUAL_WIELD:
            case CardSelectTask::NIGHTMARE:
            case CardSelectTask::RECYCLE:
            case CardSelectTask::SETUP:
            case CardSelectTask::EXHAUST_MANY:
            case CardSelectTask::GAMBLE:
                if (sourceIdx >= 0 && sourceIdx < bc.cards.cardsInHand)
                    return bc.cards.hand[sourceIdx];
                break;

            case CardSelectTask::HEADBUTT:
            case CardSelectTask::HOLOGRAM:
            case CardSelectTask::LIQUID_MEMORIES_POTION:
            case CardSelectTask::MEDITATE:
                if (sourceIdx >= 0 && sourceIdx < bc.cards.discardPile.size())
                    return bc.cards.discardPile[sourceIdx];
                break;

            case CardSelectTask::SECRET_TECHNIQUE:
            case CardSelectTask::SECRET_WEAPON:
            case CardSelectTask::SEEK:
                if (sourceIdx >= 0 && sourceIdx < bc.cards.drawPile.size())
                    return bc.cards.drawPile[sourceIdx];
                break;

            case CardSelectTask::EXHUME:
                if (sourceIdx >= 0 && sourceIdx < bc.cards.exhaustPile.size())
                    return bc.cards.exhaustPile[sourceIdx];
                break;

            // --- 情况 B: 只有 CardId，需要实例化 ---
            case CardSelectTask::DISCOVERY: {
                // 使用 const_cast 绕过之前的 const 问题
                auto& nonConstInfo = const_cast<CardSelectInfo&>(bc.cardSelectInfo);
                const auto& opts = nonConstInfo.discovery_Cards(); // 假设这里是 fixed_list<CardId, 3>
                
                if (sourceIdx >= 0 && sourceIdx < 3) {
                    // 【关键】手动实例化：把 CardId 变成 CardInstance
                    return CardInstance(opts[sourceIdx]); 
                }
                break;
            }

            case CardSelectTask::CODEX: {
                if (sourceIdx == 3) break; // 跳过
                
                auto& nonConstInfo = const_cast<CardSelectInfo&>(bc.cardSelectInfo);
                const auto& opts = nonConstInfo.codexCards();
                
                if (sourceIdx >= 0 && sourceIdx < 3) {
                    // 【关键】手动实例化
                    return CardInstance(opts[sourceIdx]);
                }
                break;
            }
            
            default:
                break;
        }
    }

    // 返回一个无效卡牌作为 "nullptr" 的替代品
    // 假设 CardInstance 有默认构造函数生成 INVALID，或者手动构造
    return CardInstance(CardId::INVALID);
}

const Monster* ActionEntityResolver::resolveTargetMonster(const BattleContext& bc) const {
    // 只有打牌和喝药可能涉及目标
    if (actionType == search::ActionType::CARD || 
        actionType == search::ActionType::POTION) {

        // 特殊情况：药水丢弃 (targetIdx > 5) 不是指向目标
        if (actionType == search::ActionType::POTION && targetIdx > 5) {
            return nullptr;
        }

        // 验证索引合法性
        if (targetIdx >= 0 && targetIdx < bc.monsters.monsterCount) {
            const auto& m = bc.monsters.arr[targetIdx];
            // 双重验证：确保怪物是可被选中的 (或者是尸体但逻辑允许? 通常只关心活的)
            // if (m.isTargetable()) 
            return &m;
        }
    }
    return nullptr;
}

Potion ActionEntityResolver::resolvePotion(const BattleContext& bc) const {
    if (actionType == search::ActionType::POTION) {
        if (sourceIdx >= 0 && sourceIdx < bc.potionCapacity) {
            return bc.potions[sourceIdx];
        }
    }
    return Potion::INVALID;
}


static int8_t getCardTypeInt(CardType t) {
    switch (t) {
        case CardType::ATTACK: return 0;
        case CardType::SKILL:  return 1;
        case CardType::POWER:  return 2;
        case CardType::STATUS: return 4;
        case CardType::CURSE:  return 3;
        default: return 1; 
    }
}

void fillCardData(ObservationState &Obstate, const BattleContext &bc) {
    // 1. 获取引用
    auto &all_cards = Obstate.all_cards; // std::array
    auto &count_ref = Obstate.valid_card_count; // int16_t
    
    // 2. 初始化
    count_ref = 0;
    std::memset(&all_cards, 0, sizeof(all_cards));

    // 定义最大容量常量，防止越界
    const int CAPACITY = MAX_CARDS; 
    const auto &cm = bc.cards;

   
    auto add_card = [&](const CardInstance &c, float location_code) {
        if (count_ref >= CAPACITY) return;
        if (c.getId() == CardId::INVALID) return;

        // 获取当前写入位置的引用
        CardData &data = all_cards[count_ref];

        fillOneCardInstanceDataBattle(Obstate, c, data, location_code,bc.player.energy);

        count_ref++;
    };

    // -------------------------------------------------------
    // 按顺序遍历所有区域
    // -------------------------------------------------------

    // 1. Hand (手牌) [Location: 1]
    // 必须用 cardsInHand，不能遍历整个 array
    for (int i = 0; i < cm.cardsInHand; ++i) {
        add_card(cm.hand[i], 1);
    }

    // 2. Draw Pile (抽牌堆) [Location: 2]
    for (const auto &c : cm.drawPile) {
        add_card(c, 2);
    }

    // 3. Discard Pile (弃牌堆) [Location: 3]
    for (const auto &c : cm.discardPile) {
        add_card(c, 3);
    }

    // 4. Exhaust Pile (消耗堆) [Location: 4]
    for (const auto &c : cm.exhaustPile) {
        add_card(c, 4);
    }

    // 5. Stasis Cards (被铜人偷走的卡) [Location: 5]
    for (const auto &c : cm.stasisCards) {
        add_card(c, 5);
    }
    Obstate.valid_card_count = count_ref;
    // 此时 valid_card_count 已经更新为实际总数
    // 数组中 count 之后的元素全是 0 (因为开头 memset 了)
}


void fillCardData(ObservationState &Obstate, const GameContext &gc) {
    // 1. 获取引用
    auto &all_cards = Obstate.all_cards;
    auto &count_ref = Obstate.valid_card_count;
    
    // 2. 初始化
    count_ref = 0;
    std::memset(&all_cards, 0, sizeof(all_cards));

    const int CAPACITY = MAX_CARDS;
    
    for (const auto &c : gc.deck.cards) {
        if (count_ref >= CAPACITY) break;

        // 获取写入位置
        CardData &data = all_cards[count_ref];

        fillOneCardDataGame(Obstate,c, data);

         // 计数器 +1

        count_ref++;
    }
    Obstate.valid_card_count = count_ref;
}

void fillOneCardInstanceDataBattle(ObservationState &Obstate, const CardInstance &c, CardData &data, float location_code, float energy_available) {

    // --- A. 基础信息 ---
        data.id = (int16_t)c.getId();
        data.type = getCardTypeInt(c.getType());
        data.location = location_code;
        data.special_data = c.specialData;

        // --- B. 费用处理 (X费修正) ---
        if (c.isXCost()) {
            // 如果是 X 费，费用 = 玩家当前能量
            data.current_cost = energy_available;
            data.is_x_cost = true;
        } else {
            // 否则 = 当前回合实际费用 (costForTurn)
            data.current_cost = (int16_t)c.costForTurn;
            data.is_x_cost = false;
        }
        int16_t baseDmg = (int16_t)getBaseDamage(c.getId(), c.isUpgraded());
        data.damage = (baseDmg > 0) ? baseDmg : 0;
        data.is_upgraded = c.isUpgraded();
        data.is_exhaust = c.doesExhaust();
        data.is_ethereal = c.isEthereal();
        data.has_self_retain = c.hasSelfRetain();
    
}
void fillOneCardDataGame(ObservationState &Obstate, const Card &c, CardData &data) {
    // --- A. 基础信息 ---
        data.id = (int16_t)c.id;
        data.type = getCardTypeInt(c.getType());
        data.location = 4; // 4 代表 DECK (牌组中)
        
        // misc 在 Card 类中通常对应战斗中的 specialData (如遗传算法积累的数值)
        data.special_data = (int16_t)c.misc; 
        data.damage = (int16_t)c.getBaseDamage();
        CardInstance temp_inst(c); 
        data.current_cost = temp_inst.cost; 
        data.is_x_cost = temp_inst.isXCost();

        data.is_upgraded = c.isUpgraded();
        data.is_exhaust = temp_inst.doesExhaust();
        data.is_ethereal = temp_inst.isEthereal();
        data.has_self_retain = temp_inst.hasSelfRetain();
}
void fillOneMonsterData(ObservationState &Obstate, const Monster &m, MonsterData &mos_data, const BattleContext &bc) {
    auto &mos_buffs = mos_data.buffs;
    mos_data.id = static_cast<int16_t>(m.id);
    mos_data.is_alive = m.isAlive() ? 1.0f : 0.0f;
    mos_data.hp = m.curHp;
    mos_data.max_hp = m.maxHp;
    mos_data.monster_moves_id = static_cast<int16_t>(m.moveHistory[0]);
    DamageInfo base_info = m.getMoveBaseDamage(bc);
    mos_data.attack_dmg = static_cast<int16_t>(base_info.damage);
    mos_data.attack_times = static_cast<int8_t>(base_info.attackCount);
    mos_data.block = m.block;
    fillFromMonsterBuffData(Obstate, m, mos_buffs);
    for (int i = 0; i < MAX_ACTION_MEMORY; ++i){
    mos_data.action_history[i] = static_cast<int16_t>(m.moveHistory[i+1]);
    }
    mos_data.isEscapingB = m.isEscapingB ? 1.0f : 0.0f;
    mos_data.halfDead = m.halfDead ? 1.0f : 0.0f;
    mos_data.escapeNext = m.escapeNext ? 1.0f : 0.0f;  
}

void fillGlobalData(ObservationState &Obstate, const GameContext &gc) {
    Obstate.global.named.red_key = gc.redKey ? 1.0f : 0.0f;
    Obstate.global.named.green_key = gc.greenKey ? 1.0f : 0.0f;
    Obstate.global.named.blue_key = gc.blueKey ? 1.0f : 0.0f;
    Obstate.global.named.gold_log = log(gc.gold + 1);
    Obstate.global.named.floor = gc.floorNum;

    
    Obstate.screen_type_id = static_cast<int16_t>(gc.screenState);
    Obstate.card_select_type_id = static_cast<int16_t>(gc.info.selectScreenType);

    int clean_event_progress = 0; 
    if (gc.screenState == sts::ScreenState::EVENT_SCREEN) {
    switch (gc.curEvent) {
        // 1. 使用 phase 的事件
        case sts::Event::DEAD_ADVENTURER:
            clean_event_progress = gc.info.phase;
            break;
            
        // 2. 使用 eventData 的事件
        case sts::Event::MATCH_AND_KEEP:
        case sts::Event::CURSED_TOME:
        case sts::Event::SCRAP_OOZE:
            clean_event_progress = gc.info.eventData;
            break;
            
        // 3. 其他所有单步事件，这俩变量全是脏数据，强制为 0！
        default:
            clean_event_progress = 0; 
            break;
        }
    }
    Obstate.phase = clean_event_progress;
    
    Obstate.lastRoom = static_cast<int16_t>(gc.lastRoom);
    Obstate.curEvent = static_cast<int16_t>(gc.curEvent);
    Obstate.curRoom = static_cast<int16_t>(gc.curRoom);

    Obstate.character_id = static_cast<int16_t>(gc.cc);
    Obstate.ascension = static_cast<int16_t>(gc.ascension);
    Obstate.act = static_cast<int16_t>(gc.act);

}

void fillGlobalBattleData(ObservationState &Obstate, const BattleContext &bc) {
   Obstate.global.named.energy_current = bc.player.energy;
    Obstate.global.named.energy_max = bc.player.energyPerTurn;
    Obstate.global.named.block = bc.player.block;
    
    Obstate.global.named.turn_count = bc.turn;
    Obstate.global.named.cards_played = bc.player.cardsPlayedThisTurn;
    Obstate.global.named.attacks_played = bc.player.attacksPlayedThisTurn;
    Obstate.global.named.skills_played = bc.player.skillsPlayedThisTurn;
    Obstate.global.named.cards_discarded = bc.player.cardsDiscardedThisTurn;
    Obstate.global.named.timesDamagedThisCombat = bc.player.timesDamagedThisCombat;

    Obstate.global.named.orange_pellets_mask = bc.player.orangePelletsCardTypesPlayed.to_ulong();

    Obstate.global.named.combust_hp_loss = bc.player.combustHpLoss;
    Obstate.global.named.deva_energy = bc.player.devaFormEnergyPerTurn;
    Obstate.global.named.echo_form_count = bc.player.echoFormCardsDoubled;
    Obstate.global.named.panache_count = bc.player.panacheCounter;
    
    Obstate.global.named.bomb_damage_1 = bc.player.bomb1;
    Obstate.global.named.bomb_damage_2 = bc.player.bomb2;
    Obstate.global.named.bomb_damage_3 = bc.player.bomb3;

    Obstate.global.named.hand_normality = bc.cards.handNormalityCount ? 1.0f : 0.0f;
    Obstate.global.named.hand_pain = bc.cards.handPainCount ? 1.0f : 0.0f;
    Obstate.global.named.hand_blood = bc.cards.handBloodCardCount ? 1.0f : 0.0f;
    Obstate.global.named.strike_count = bc.cards.strikeCount;

    Obstate.global.named.happy_flower_count = bc.player.happyFlowerCounter;
    Obstate.global.named.incense_burner_count = bc.player.incenseBurnerCounter;
    Obstate.global.named.TheInk_count = bc.player.inkBottleCounter;
    Obstate.global.named.inserter_count = bc.player.inserterCounter;
    Obstate.global.named.nunchaku_count = bc.player.nunchakuCounter;
    Obstate.global.named.pen_nib_count = bc.player.penNibCounter;
    Obstate.global.named.sundial_count = bc.player.sundialCounter;
    Obstate.global.named.haveUsedNecronomiconThisTurn = bc.player.haveUsedNecronomiconThisTurn ? 1.0f : 0.0f;

    Obstate.input_state_id = static_cast<int16_t>(bc.inputState);
    if(Obstate.input_state_id == static_cast<int16_t>(InputState::CARD_SELECT)){
        Obstate.card_select_task_id = static_cast<int16_t>(bc.cardSelectInfo.cardSelectTask);
    }
    else{    
        Obstate.card_select_task_id = static_cast<int16_t>(CardSelectTask::INVALID);
    }

}

int getUsablePotionNum(const std::array<Potion, 5> &potions) {
    int count = 0;
    for (const auto &p : potions) {
        switch (p) {
            case Potion::SMOKE_BOMB:
            // todo make this skip the remainder of the combat
            case Potion::INVALID:
            case Potion::EMPTY_POTION_SLOT:
            case Potion::FAIRY_POTION:
                continue; // 不可用
            default:
                count++;
        }
    }
    return count;
}



void fillFromPlayerBuffData(ObservationState &Obstate, const Player &p) {
    auto &list = Obstate.player_buffs.layer_list;

    // 2. 【关键】先清零！防止上一帧的数据残留
    // 如果你在 ObservationState 构造函数里清过且每回合新建对象，这步可跳过，但建议保留以防万一
    std::memset(list, 0, sizeof(list));

    for (int i = 1; i < PLAYER_BUFF_NUM; ++i) {
        
        // --- 核心步骤 A：检查位掩码 (Bit Check) ---
        // 这是最快的检查，包含了所有存在的 Buff
        bool has_bit = false;
        if (i < 64) {
            has_bit = (p.statusBits0 & (1ULL << i));
        } else {
            has_bit = (p.statusBits1 & (1ULL << (i - 64)));
        }

        if (has_bit) {
            list[i] = 1; // 只要存在，至少为 1 层
        }
    }
    list[static_cast<int>(PlayerStatus::STRENGTH)]  = (int16_t)p.strength;
    list[static_cast<int>(PlayerStatus::DEXTERITY)] = (int16_t)p.dexterity;
    list[static_cast<int>(PlayerStatus::FOCUS)]     = (int16_t)p.focus;
    list[static_cast<int>(PlayerStatus::ARTIFACT)]  = (int16_t)p.artifact;

    for (auto const& [status, amount] : p.statusMap) {
        int idx = static_cast<int>(status);
        if (idx >= 0 && idx < PLAYER_BUFF_NUM) {
            list[idx] = amount;
        }
    }

}

void fillFromMonsterBuffData(ObservationState &Obstate, const Monster &m, MonsterBuffData &mos) {
    // 假设 mos 内部有一个数组叫做 layer_list
    auto &list = mos.layer_list;

    // STEP 0: 归零 (非常重要！防止残留上一帧的数据)
    // 必须确保 MONSTER_BUFF_NUM 是正确的最大值
    std::memset(list, 0, sizeof(list));

    // STEP 1: 遍历所有可能的 Buff ID
    // 从 1 开始，因为 0 通常是 INVALID
    for (int i = 1; i < MONSTER_BUFF_NUM; ++i) {
        
        bool has_bit = (m.statusBits & (1ULL << i));

        if (has_bit) {
            // A. 默认赋值 1
            // 这解决了所有像 Intangible(无实体) 这样的布尔型 Buff
            list[i] = 1;

            auto s = static_cast<MonsterStatus>(i);

            // B. 覆盖数值：显式成员变量 (Explicit Member Variables)
            // 这些变量在 Monster 类中有直接定义
            switch (s) {
                case MS::ARTIFACT:         list[i] = m.artifact; continue;
                case MS::BLOCK_RETURN:     list[i] = m.blockReturn; continue;
                case MS::CHOKED:           list[i] = m.choked; continue;
                case MS::CORPSE_EXPLOSION: list[i] = m.corpseExplosion; continue;
                case MS::LOCK_ON:          list[i] = m.lockOn; continue;
                case MS::MARK:             list[i] = m.mark; continue;
                case MS::METALLICIZE:      list[i] = m.metallicize; continue;
                case MS::PLATED_ARMOR:     list[i] = m.platedArmor; continue;
                case MS::POISON:           list[i] = m.poison; continue;
                case MS::REGEN:            list[i] = m.regen; continue;
                case MS::SHACKLED:         list[i] = m.shackled; continue;
                case MS::STRENGTH:         list[i] = m.strength; continue;
                case MS::VULNERABLE:       list[i] = m.vulnerable; continue;
                case MS::WEAK:             list[i] = m.weak; continue;
                default: break; 
            }

            // C. 覆盖数值：共享变量 0 (UniquePower0)
            // 包含：仪式、飞行、时间扭曲、荆棘等
            switch (s) {
                case MS::ANGRY:
                case MS::BEAT_OF_DEATH:
                case MS::CURIOSITY:
                case MS::CURL_UP:
                case MS::ENRAGE:
                case MS::FADING:
                case MS::FLIGHT:
                case MS::GENERIC_STRENGTH_UP:
                case MS::INTANGIBLE:
                case MS::MALLEABLE:
                case MS::MODE_SHIFT:
                case MS::RITUAL:
                case MS::SLOW:
                case MS::SPORE_CLOUD:
                case MS::THIEVERY:
                case MS::THORNS:
                case MS::TIME_WARP:
                    list[i] = m.uniquePower0;
                    continue;
                default: continue;
            }

            // D. 覆盖数值：共享变量 1 (UniquePower1)
            // 包含：无敌、反伤等
            switch (s) {
                case MS::INVINCIBLE:
                case MS::REACTIVE:
                case MS::SHARP_HIDE:
                    list[i] = m.uniquePower1;
                    continue;
                default: continue;
            }
        }
    }
}

void fillMapData(ObservationState &Obstate, const GameContext &gc) {
    // 记录燃烧精英位置
    // for map node
    Map &map = *gc.map;
    Obstate.burned_Elite_position[0] = map.burningEliteX;
    Obstate.burned_Elite_position[1] = map.burningEliteY;
    Obstate.player_position[0] = static_cast<int16_t>(gc.curMapNodeX);
    Obstate.player_position[1] = static_cast<int16_t>(gc.curMapNodeY);
    auto &nodes = map.nodes;
    for (int y = 0; y < MAP_HEIGHT; ++y) {
        for (int x = 0; x < MAP_WIDTH; ++x) {
            const auto &original_node = nodes[y][x];
            auto &obs_node = Obstate.map_nodes[y][x];
            obs_node.room = static_cast<int16_t>(original_node.room);
            obs_node.x = static_cast<int16_t>(original_node.x);
            obs_node.y = static_cast<int16_t>(original_node.y);
            for (int e = 0; e < 3; ++e) {
                if(e < original_node.edgeCount){
                    obs_node.edges[e] = original_node.edges[e];
                }
                else{
                    obs_node.edges[e] = -1;
                }
            }
            obs_node.is_burned_Elite = (x == map.burningEliteX && y == map.burningEliteY);
            obs_node.is_player_position = (x == gc.curMapNodeX && y == gc.curMapNodeY);
        }
    }
    
}

void fillChoicesFromGameActions(ObservationState &Obstate, const GameContext &gc) {
    std::array<ChoiceData, MAX_CHOICES> &choices = Obstate.choices;
    Obstate.choice_count = 0;
    std::vector<search::GameAction> legal_actions =search::GameAction::getAllActionsInState(gc); 
    std::array<int,16> action_encode_buffer = {0}; 
    for (search::GameAction &ga : legal_actions) {
        if (Obstate.choice_count >= MAX_CHOICES) break;

        ChoiceData &ch = choices[Obstate.choice_count];

        // 填充 ChoiceData
        ch.type =  static_cast<int8_t>(ga.getRewardsActionType()); // Action Type
        ch.source_idx = static_cast<int8_t>(ga.getIdx1());
        ch.target_idx = static_cast<int8_t>(ga.getIdx2()); 
        ch.reward_type_id_plus1 = static_cast<int8_t>(ga.getRewardsActionType()) + 1;
        ch.gc_idx1_plus1 = static_cast<int8_t>(ga.getIdx1()) + 1;
        ch.gc_idx2_plus1 = static_cast<int8_t>(ga.getIdx2()) + 1; // pay attention when not used, default = 0
        actionToEncode(ga, action_encode_buffer);
        Obstate.action_encoding_list[Obstate.choice_count] = action_encode_buffer;
        Obstate.choice_count++;
        if(gc.screenState == ScreenState::SHOP_ROOM){
            int ch_idx = static_cast<int>(ga.getIdx1());
            switch (ga.getRewardsActionType()) {
                case search::GameAction::RewardsActionType::CARD:
                    fillOneCardDataGame(Obstate,gc.info.shop.cards[ch_idx], ch.card);
                    ch.gold_gain = -gc.info.shop.prices[ch_idx];
                    break;

                case search::GameAction::RewardsActionType::RELIC:
                    ch.relic_id_plus1 = static_cast<int16_t>(gc.info.shop.relics[ch_idx]) + 1;
                    ch.gold_gain = -gc.info.shop.prices[ch_idx+7];
                    break;

                case search::GameAction::RewardsActionType::POTION:
                    ch.use_potion_id = static_cast<int16_t>(gc.info.shop.potions[ch_idx]);
                    ch.gold_gain = -gc.info.shop.prices[ch_idx+10];
                    break;
                
                case search::GameAction::RewardsActionType::CARD_REMOVE:
                    ch.gold_gain = -gc.info.shop.removeCost;
                    break;
                default: break;
            }

        }

        if(gc.screenState == ScreenState::REWARDS){
            auto &r = gc.info.rewardsContainer;
            if(ga.getRewardsActionType() == search::GameAction::RewardsActionType::CARD){
                fillOneCardDataGame(Obstate,r.cardRewards[ga.getIdx1()][ga.getIdx2()], ch.card);
            }
            else if(ga.getRewardsActionType() == search::GameAction::RewardsActionType::RELIC){
                ch.relic_id_plus1 = static_cast<int16_t>(r.relics[ga.getIdx1()]) + 1;
            }
            else if(ga.getRewardsActionType() == search::GameAction::RewardsActionType::POTION){
                ch.use_potion_id = static_cast<int16_t>(r.potions[ga.getIdx1()]) ;
            }
            else if(ga.getRewardsActionType() == search::GameAction::RewardsActionType::GOLD){
                ch.gold_gain = r.gold[ga.getIdx1()];
            }
            else if(ga.getRewardsActionType() == search::GameAction::RewardsActionType::KEY){
                ch.key_type = r.sapphireKey ? 2 : (r.emeraldKey ? 1 : 3);
            }
        }
        if(gc.screenState == ScreenState::BOSS_RELIC_REWARDS){
            auto &r = gc.info.bossRelics;
            ch.relic_id_plus1 = static_cast<int16_t>(r[ga.getIdx1()]) + 1;
        }

    }
    for (int i = 0; i < gc.potionCount; ++i) {
        if (Obstate.choice_count >= MAX_CHOICES) break;
        const Potion &p = gc.potions[i];
        if (p == Potion::INVALID || p == Potion::EMPTY_POTION_SLOT) continue;

        //discard potion action
        ChoiceData &ch = choices[Obstate.choice_count];
        ch.type = ObsMapper::use_discard_potion_type(); // Potion Action
        ch.source_idx = static_cast<int8_t>(i);
        ch.target_idx = -1; // 默认无目标
        ch.use_potion_id = static_cast<int16_t>(p) ;
        ch.potion_action = static_cast<int>(PotionActionMode::DISCARD);// discard
        Obstate.action_encoding_list[Obstate.choice_count][3] =static_cast<int>(ch.type) + 1;
        Obstate.action_encoding_list[Obstate.choice_count][4] =static_cast<int>(ch.source_idx);
        Obstate.action_encoding_list[Obstate.choice_count][5] = 6;
        Obstate.choice_count++;

        if(p == Potion::BLOOD_POTION||p == Potion::FRUIT_JUICE||p == Potion::ENTROPIC_BREW){
                //use potion action
            ChoiceData &ch2 = choices[Obstate.choice_count];
            ch2.type = ObsMapper::use_discard_potion_type(); // Potion Action
            ch2.source_idx = static_cast<int8_t>(i);
            ch2.target_idx = -1; // 默认无目标// 当和药水无关时默认为0， 和药水有关且没有目标时为-1
            ch2.use_potion_id = static_cast<int16_t>(p);
            ch2.potion_action = static_cast<int>(PotionActionMode::USE);// use
            Obstate.action_encoding_list[Obstate.choice_count][3] =static_cast<int>(ch.type) + 1;
            Obstate.action_encoding_list[Obstate.choice_count][4] =static_cast<int>(ch.source_idx);
            Obstate.action_encoding_list[Obstate.choice_count][5] =static_cast<int>(ch.target_idx);
            Obstate.choice_count++;
        }
    }
    

}

std::string fmt(float f) {
    std::stringstream ss;
    if (std::abs(f - std::round(f)) < 0.001f) {
        ss << (int)std::round(f);
    } else {
        ss << std::fixed << std::setprecision(2) << f;
    }
    return ss.str();
}

// 辅助：打印 Action 详情
void printActionInfo(const sts::search::Action &a) {
    std::cout << "[Action] Type=" << (int)a.getActionType()
              << " Src=" << a.getSourceIdx() 
              << " Tgt=" << a.getTargetIdx();
    
    if (a.getActionType() == sts::search::ActionType::POTION) {
        if (a.getTargetIdx() > 5) std::cout << " (Discard)";
        else std::cout << " (Drink)";
    }
    std::cout << std::endl;
}

void printDebugObservation(ObservationState &Obstate, const BattleContext &bc) {
    std::cout << "========== [OBSERVATION DEBUG] ==========" << std::endl;
    
    // 1. 打印全局关键数值
    auto& g = Obstate.global.named;
    printf("Global: HP: %.0f/%.0f | Gold_Log: %.2f | Floor: %.0f | Energy: %.0f\n", 
           g.hp, g.max_hp, g.gold_log, g.floor, g.energy_current);

    // 2. 打印怪物状态
    std::cout << "Monsters (" << Obstate.monster_count << "):" << std::endl;
    for (int i = 0; i < Obstate.monster_count; ++i) {
        auto& m = Obstate.monsters[i];
        if (m.is_alive < 0.5f) { // 0.0 代表存活
            printf("  [%d] ID: %.0f | HP: %.0f/%.0f | Intent: %.0f | Dmg: %.0f x %.0f\n", 
                   i, m.id, m.hp, m.max_hp, m.monster_moves_id, m.attack_dmg, m.attack_times);
        }
    }

    // 3. 打印手牌 (Location == 0)
    std::cout << "Hand Cards:" << std::endl;
    for (int i = 0; i < Obstate.valid_card_count; ++i) {
        auto& c = Obstate.all_cards[i];
        if (c.location == 0) { // 只看手牌
            printf("  Idx: %d | ID: %.0f,%s | Cost: %.0f | Dmg: %.0f | Upgraded: %s\n", 
                   i, c.id,cardEnumStrings[int(c.id)] ,c.current_cost, c.damage, c.is_upgraded ? "Y" : "N");
        }
    }

    // 4. 打印当前合法动作 (Choices)
    std::cout << "Legal Choices (" << Obstate.choice_count << "):" << std::endl;
    for (int i = 0; i < Obstate.choice_count; ++i) {
        auto& ch = Obstate.choices[i];
        printf("  [%d] Type: %.0f | Src: %.0f | Tgt: %.0f | EndTurn: %.0f\n", 
               i, ch.type, ch.source_idx, ch.target_idx, ch.is_end_turn);
    }
    // 在 printDebugObservation 中增加：
    printf("Input State: %.0f\n", Obstate.input_state_id);
    printf("Card Select Task: %s\n",cardSelectTaskStrings[static_cast<int>(Obstate.card_select_task_id)]);
    printf("Pile Sizes - Draw: %d | Discard: %d | Exhaust: %d\n", 
        (int)bc.cards.drawPile.size(), (int)bc.cards.discardPile.size(), (int)bc.cards.exhaustPile.size());
    std::cout << "=========================================" << std::endl;
    
    std::cout << "\n================ BATTLE STATE LOG ================\n";
    
    // 1. 打印动作

    // 2. 全局状态对比
    std::cout << "\n--- Global State (Real vs Obs) ---\n";
    std::cout << "HP:     " << bc.player.curHp << "/" << bc.player.maxHp 
              << "  vs  " << fmt(Obstate.global.named.hp) << "/" << fmt(Obstate.global.named.max_hp) << "\n";
    std::cout << "Energy: " << bc.player.energy 
              << "      vs  " << fmt(Obstate.global.named.energy_current) << "\n";
    std::cout << "Block:  " << bc.player.block 
              << "      vs  " << fmt(Obstate.global.named.block) << "\n";

    // 3. 手牌对比
    std::cout << "\n--- Hand (Real: " << bc.cards.cardsInHand 
              << " | Obs: " << Obstate.valid_card_count << ") ---\n";
    
    int limit = std::min((int)bc.cards.cardsInHand, (int)Obstate.valid_card_count);
    for (int i = 0; i < limit; ++i) {
        const auto &real_c = bc.cards.hand[i];
        const auto &obs_c = Obstate.all_cards[i]; // 假设这是 float 结构

        std::cout << "Card[" << i << "]: "
                  << "ID(" << (int)real_c.id << " vs " << fmt(obs_c.id) << ") "
                  << "Cost(" <<static_cast<int>(real_c.cost) << " vs " << fmt(obs_c.current_cost) << ") "
                  << "Type(" << (int)real_c.getType() << " vs " << fmt(obs_c.type) << ") ";
        
        // 检查布尔值转换
        if (real_c.isUpgraded()) std::cout << "[UPG] ";
        if (obs_c.is_upgraded > 0.5f) std::cout << "[Obs:UPG] ";
        
        std::cout << "\n";
    }

    // 4. 怪物对比
    std::cout << "\n--- Monsters ---\n";
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &real_m = bc.monsters.arr[i];
        if (!real_m.isTargetable()) continue; // 只打印活着的
        
        // 注意：你需要确保 ObservationState 里的 monsters 也是按这个顺序填充的
        const auto &obs_m = Obstate.monsters[i]; 

        std::cout << "Mon[" << i << "]: "
                  << "ID(" << (int)real_m.id << " vs " << fmt(obs_m.id) << ") "
                  << "HP(" << real_m.curHp << " vs " << fmt(obs_m.hp) << ") "
                  << "Block(" << real_m.block << " vs " << fmt(obs_m.block) << ")\n";
    }

    std::cout << "==================================================\n";
    std::cout.flush();
}



char getRoomSymbol(int room_id) {
    // 假设 Room 枚举对应的整数，你需要根据你的 sts_lightspeed 定义调整
    switch (room_id) {
        case 1: return 'M'; // Monster (小怪)
        case 2: return '?'; // Event (事件)
        case 3: return 'E'; // Elite (精英)
        case 4: return 'R'; // Rest (火堆)
        case 5: return '$'; // Shop (商店)
        case 6: return 'T'; // Treasure (宝箱)
        case 7: return 'B'; // Boss (Boss)
        case 0: return '.'; // None/Empty (空节点)
        default: return ' ';
    }
}

void printMapDebug(ObservationState &Obstate, const GameContext &gc) {
    printf("\n========== MAP VISUALIZATION ==========\n");
    
    // 获取燃烧精英坐标
    int burnX = Obstate.burned_Elite_position[0];
    int burnY = Obstate.burned_Elite_position[1];
    
    // 获取玩家坐标
    int playerX = Obstate.player_position[0];
    int playerY = Obstate.player_position[1];

    // 倒序遍历 Y 轴 (因为游戏地图第15层在屏幕最上方，第1层在最下方)
    for (int y = MAP_HEIGHT - 1; y >= 0; --y) {
        printf("Height %2d | ", y + 1); // 打印层数

        for (int x = 0; x < MAP_WIDTH; ++x) {
            MapNodeData &node = Obstate.map_nodes[y][x];
            char symbol =*roomStrings[(int)node.room]; // 获取房间符号

            // 如果是空节点，直接打印占位符
            if (node.room == 0 || node.room == static_cast<int>(Room::NONE)) {
                printf("   .   "); 
                continue;
            }

            // 装饰符号前缀/后缀
            char pre = ' ';
            char post = ' ';

            // 标记玩家位置 []
            if (x == playerX && y == playerY) {
                pre = '['; post = ']';
            }
            // 标记燃烧精英 * (如果当前格是精英且坐标匹配)
            else if (x == burnX && y == burnY) {
                pre = '*'; post = '*';
            }

            // 打印节点: 例如 " [M] " 或 " *E* "
            printf(" %c%c%c ", pre, symbol, post);
        }
        
        // 换行前打印该层部分节点的连接关系（可选，调试用）
        printf(" | Edges: ");
        for(int x=0; x<MAP_WIDTH; ++x) {
             auto &node = Obstate.map_nodes[y][x];
             if(node.room != 0) {
                 // 简单检查是否有边
                 if(node.edges[0] != -1 || node.edges[1] != -1 || node.edges[2] != -1)
                    printf("%.0f->[%.0f,%.0f,%.0f] ", x, node.edges[0], node.edges[1], node.edges[2]);
             }
        }
        printf("\n");
    }
    printf("=======================================\n");
}
    
void fillStateBattle(ObservationState &Obstate, const GameContext &gc, const BattleContext &bc) {
    // std::cout << "[BATTLE] "
    //           << "Turn: " << bc.turn << " | "
    //           << "HP: " << bc.player.curHp << "/" << bc.player.maxHp << " | "
    //           << "Energy: " << bc.player.energy << " | "
    Obstate.reset();
    fillGlobalData(Obstate, gc);
    fillGlobalBattleData(Obstate, bc);
    if(gc.screenState == ScreenState::BATTLE){
            Obstate.global.named.hp = bc.player.curHp;Obstate.global.named.max_hp = bc.player.maxHp; }
    else{   Obstate.global.named.hp = gc.curHp; Obstate.global.named.max_hp = gc.maxHp; }
    fillFromPlayerBuffData(Obstate, bc.player);
    Obstate.valid_card_count = bc.cards.drawPile.size() + bc.cards.discardPile.size() 
        + bc.cards.hand.size() + bc.cards.exhaustPile.size()+bc.cards.stasisCards.size();
    fillCardData(Obstate, bc);
    
    Obstate.monster_count = bc.monsters.monsterCount;
    for (int i = 0; i < Obstate.monster_count; ++i) {
        const auto &m = bc.monsters.arr[i];
        auto &mos_data = Obstate.monsters[i];
        fillOneMonsterData(Obstate, m, mos_data, bc);
    }

    Obstate.relic_count = gc.relics.size();
    for (int i = 0; i < Obstate.relic_count; ++i) {
        Obstate.relics[i].id = static_cast<int16_t>(gc.relics.relics[i].id);
    }

    Obstate.potion_count = gc.potionCount;
    Obstate.potion_capacity = gc.potionCapacity;
    for (int i = 0; i < Obstate.potion_count; ++i) {
        Obstate.potions[i] = static_cast<int16_t>(gc.potions[i]);
    }

    fillMapData(Obstate, gc);

    auto &ch = Obstate.choices;
    fixed_list<ActionEntityResolver, MAX_CHOICES> actions;
    getLegalCardBattleAction(bc, actions);
    getLegalPotionBattleAction(bc, actions);
    getLegalEndTurnAction(bc, actions);
    getCardSelectActions(bc, actions);
    Obstate.choice_count = static_cast<int16_t>(actions.size());
    for (int i = 0; i < Obstate.choice_count; ++i) {
        const auto &action = actions[i];
        auto &choice = ch[i];
        choice.source_idx = static_cast<int8_t>(action.sourceIdx);
        choice.target_idx = static_cast<int8_t>(action.targetIdx);
        choice.type = static_cast<int8_t>(action.actionType);
        Obstate.action_encoding_list[i][0] = static_cast<int8_t>(action.actionType) + 1;
        Obstate.action_encoding_list[i][1] = static_cast<int8_t>(action.sourceIdx);   //注意这里只有第一个idx是加一的，其他的照旧
        Obstate.action_encoding_list[i][2] = static_cast<int8_t>(action.targetIdx);

        if(action.actionType == search::ActionType::CARD){
            fillOneCardInstanceDataBattle(Obstate,action.resolveCard(bc),choice.card,0,bc.player.energy);
            if(action.targetIdx >=0 and action.targetIdx < bc.monsters.monsterCount){
                const auto* monster_p = action.resolveTargetMonster(bc);
                if(monster_p){ fillOneMonsterData(Obstate,*monster_p,choice.monster,bc);}
            }
        }
        else if(action.actionType == search::ActionType::POTION){
            if(action.targetIdx >=0 and action.targetIdx < bc.monsters.monsterCount){
                const auto* monster_p = action.resolveTargetMonster(bc);
                if(monster_p){ fillOneMonsterData(Obstate,*monster_p,choice.monster,bc);}
            }
            choice.use_potion_id = static_cast<int16_t>(action.resolvePotion(bc));
            if(action.targetIdx >=-1 and action.targetIdx < bc.monsters.monsterCount){
                choice.potion_action =  1;
            }else{   choice.potion_action = 2;}


        }
        else if(action.actionType == search::ActionType::END_TURN){
            choice.is_end_turn = 1;
        }
        else if(action.actionType == search::ActionType::SINGLE_CARD_SELECT){
            if(bc.cardSelectInfo.cardSelectTask == CardSelectTask::CODEX  and action.sourceIdx == 3){
                 choice.is_skipping_battle_card_select = 1;
            }else{
                fillOneCardInstanceDataBattle(Obstate,action.resolveCard(bc),choice.card,0,bc.player.energy);  
            }
        }
        else if (action.actionType == search::ActionType::MULTI_CARD_SELECT)
        {
            choice.multi_select_confirm = 1;
        }
    }
    

}

void fillAgentChoiceDataFromBattleActions(ObservationState &Obstate,const BattleContext &bc, const search::Action &a) {
    
    if(bc.inputState == InputState::CARD_SELECT){
        switch (bc.cardSelectInfo.cardSelectTask) {

            case CardSelectTask::EXHAUST_MANY:
            case CardSelectTask::GAMBLE: // it will be finished only in RL learning and in python side
            //while not confirm output of nn: 
            //  just let nn to give the choices idx and change the chosen idx selected property to be 1 
                return;
        }
    } 

    for (int i = 0; i < Obstate.choice_count; ++i){
        auto &ch = Obstate.choices[i];
        if(ch.source_idx == -1 ){
            if(a.getActionType() == search::ActionType::END_TURN and ch.is_end_turn == 1){
                Obstate.real_choice_idx = static_cast<int16_t>(i);
                return;
            }
        }
        else if(ch.target_idx == -1 ){
            if(ch.source_idx == a.getSourceIdx() and static_cast<int8_t>(a.getActionType()) == ch.type){
                if(ch.potion_action == static_cast<int>(PotionActionMode::DISCARD) ){
                    continue;//这里我们先跳过了丢药的匹配，因为战斗中不会丢药
                }
                Obstate.real_choice_idx = static_cast<int16_t>(i);
                return;
            }
        }
        else if (ch.target_idx == a.getTargetIdx() and ch.source_idx == a.getSourceIdx() and static_cast<int8_t>(a.getActionType()) == ch.type){
            Obstate.real_choice_idx = static_cast<int16_t>(i);
            return;  
        }
    }
    
    printf("Warning: Action not found in choices!\n");
    a.printDesc(std::cout, bc) << std::endl; 
    // 打印出所有选项的idx 和类型和 a的类型和idx
    printf("Choices(%.0f):\n",Obstate.choice_count);
    for (int i = 0; i < Obstate.choice_count; ++i){
        auto &ch = Obstate.choices[i];
        printf("Choice %.0f: type %.0f, src %.0f, tgt %.0f\n", i, ch.type, ch.source_idx, ch.target_idx);
    }
    printf("action type%.0f ",static_cast<int>(a.getActionType()));
    printf(" action src %.0f ",a.getSourceIdx());
    printf(" action tgt %.0f \n",a.getTargetIdx());
    Obstate.real_choice_idx = -1;

}
   
void fillAgentChoiceDataFromGameActions(ObservationState &Obstate,const GameContext &gc, const search::GameAction &a) {
    int idx1 = a.getIdx1();
    int idx2 = a.getIdx2();
    int action_type = static_cast<int>(a.getRewardsActionType());
    if(action_type == static_cast<int>(search::GameAction::RewardsActionType::CARD) and  idx2 == 5){
        idx2 = 0; 
        idx1 = 0;
        action_type = static_cast<int>(search::GameAction::RewardsActionType::SKIP);       
    }
    for (int i = 0; i < Obstate.choice_count; ++i){
        auto &ch = Obstate.choices[i];
        if(ch.target_idx == -1){
            if(ch.source_idx == idx1 and static_cast<int8_t>(action_type) == ch.type){
                Obstate.real_choice_idx = static_cast<int16_t>(i);
                return;
            }
        }
        else if (ch.target_idx == idx2 and ch.source_idx == idx1 and static_cast<int8_t>(action_type) == ch.type){
            Obstate.real_choice_idx = static_cast<int16_t>(i);
            return;  
        }
    }
    printf("Warning: GameAction not found in choices!\n"); 

    // 打印出所有选项的idx 和类型和 a的类型和idx
    for (int i = 0; i < Obstate.choice_count; ++i){
        auto &ch = Obstate.choices[i];
        printf("Choice %.0f: type %.0f, src %.0f, tgt %.0f\n", i, ch.type, ch.source_idx, ch.target_idx);
    }
    printf("action type%.0f ",static_cast<int>(a.getRewardsActionType()));
    printf(" action src %.0f ",a.getIdx1());
    printf(" action tgt %.0f \n",a.getIdx2());
    a.printDesc(std::cout,gc) << std::endl;
}

void fillStepOutOfCombat(ObservationState &Obstate,const GameContext &gc) {
    
    Obstate.reset();
    fillGlobalData(Obstate,gc);
    Obstate.global.named.hp = gc.curHp; 
    Obstate.global.named.max_hp = gc.maxHp;
     
    fillCardData(Obstate,gc);
    Obstate.relic_count = gc.relics.size();
    for (int i = 0; i < Obstate.relic_count; ++i) {
        Obstate.relics[i].id = static_cast<int16_t>(gc.relics.relics[i].id);
    }
    Obstate.potion_count = gc.potionCount;
    Obstate.potion_capacity = gc.potionCapacity;
    for (int i = 0; i < Obstate.potion_count; ++i) {
        Obstate.potions[i] = static_cast<int16_t>(gc.potions[i]);
    }

    fillMapData(Obstate,gc);
    fillChoicesFromGameActions(Obstate,gc);
}



void logStepOutOfCombat(const ObservationState &Obstate, 
                             const GameContext &gc, 
                             const search::GameAction &a) {

    std::cout << "\n================ GAME STATE LOG (Map/Event) ================\n";
    
    // 1. 打印动作 (检查 Potion 编码是否正确解开)

    // 2. 状态检查
    std::cout << "\n--- Status ---\n";
    std::cout << "Floor: " << gc.floorNum << " vs " << fmt(Obstate.global.named.floor * 50.0f) << "\n"; // 假设你做了除以50的归一化
    std::cout << "HP:    " << gc.curHp << "/" << gc.maxHp
              << " vs " << fmt(Obstate.global.named.hp) << "/" << fmt(Obstate.global.named.max_hp) << "\n";
    
    // 3. 药水栏检查 (这是 GC 里的重点)
    std::cout << "\n--- Potions ---\n";
    for (int i = 0; i < gc.potionCount; ++i) {
        std::cout << "Potion[" << i << "]: " << potionNames[(int)gc.potions[i]] << "\n";
    }

    // 4. 屏幕类型
    std::cout << "Screen: " << (int)gc.screenState << " vs ID=" << fmt(Obstate.screen_type_id) << "\n";

    std::cout << "============================================================\n";
    std::cout.flush();
}

void actionToEncode(const AnyAction &a, std::array<int,16> &action_encode) {
    if (std::holds_alternative<search::Action>(a)) {
        const auto &ba = std::get<search::Action>(a);
        if(ba.getActionType() == search::ActionType::MULTI_CARD_SELECT){
            auto selected_idxs = ba.getSelectedIdxs();
            if(!selected_idxs.empty()){
                for(size_t i=0;i<selected_idxs.size();++i){
                    if (selected_idxs[i] >= 0 && selected_idxs[i] < 10) {
                        action_encode[6 + selected_idxs[i]] = 1;
                    }
                }
            }

        }
        else{
            action_encode[0] = static_cast<int>(ba.getActionType()) + 1;
            action_encode[1] = ba.getSourceIdx();
            action_encode[2] = ba.getTargetIdx();
        }
        
    } else {
        const auto &ga = std::get<search::GameAction>(a);
        action_encode[3] = static_cast<int>(ga.getRewardsActionType()) + 1;
        action_encode[4] = ga.getIdx1();
        action_encode[5] = ga.getIdx2();
    }
}
} // namespace sts