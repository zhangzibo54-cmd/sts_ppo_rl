
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "sts/sim/state_action_obs.hpp"
#include "sts/sim/rl_simulator.hpp"
#include "sts/sim/rl_expert3.hpp"
namespace py = pybind11;
using namespace sts;

// 辅助宏：计算结构体占多少个 float（用于 stride 计算）
template <typename T>
constexpr ssize_t float_stride() { return sizeof(T); }

PYBIND11_MODULE(sts_module, m) {

    // ==========================================
    // 1. 基础数据结构绑定
    // ==========================================

    // --- CardData (纯 Float 结构) ---
    py::class_<CardData>(m, "CardData")
        .def_readonly("id", &CardData::id)
        .def_readonly("type", &CardData::type)
        .def_readonly("location", &CardData::location)
        .def_readonly("damage", &CardData::damage)
        .def_readonly("block", &CardData ::block)
        .def_readonly("special_data", &CardData ::special_data)
        .def_readonly("current_cost", &CardData::current_cost)
        .def_readonly("is_upgraded", &CardData::is_upgraded)
        .def_readonly("is_exhaust", &CardData::is_exhaust)
        .def_readonly("is_ethereal", &CardData::is_ethereal)
        .def_readonly("has_self_retain", &CardData::has_self_retain)
        .def_readonly("is_x_cost", &CardData::is_x_cost)
        .def("__repr__", [](const CardData &c) {
            return "<CardData ID=" + std::to_string((int)c.id) + ">";
        });

    // --- MonsterBuffData (数组封装) ---
    py::class_<MonsterBuffData>(m, "MonsterBuffData")
        .def_property_readonly("layer_list", [](MonsterBuffData &b) -> py::array_t<float> {
            return py::array_t<float>(
                { MONSTER_BUFF_NUM }, { sizeof(float) }, b.layer_list, py::cast(b)
            );
        });

    // --- MonsterData (包含 Bool，需小心) ---
    py::class_<MonsterData>(m, "MonsterData")
        .def_readonly("id", &MonsterData::id)
        .def_readonly("is_alive", &MonsterData::is_alive)
        .def_readonly("hp", &MonsterData::hp)
        .def_readonly("max_hp", &MonsterData::max_hp)
        .def_readonly("monster_moves_id", &MonsterData::monster_moves_id)
        .def_readonly("attack_dmg", &MonsterData::attack_dmg)
        .def_readonly("attack_times", &MonsterData::attack_times)
        .def_readonly("block", &MonsterData::block)
        .def_readonly("buffs", &MonsterData::buffs)        // 嵌套访问
        .def_property_readonly("action_history", [](MonsterData &m) -> py::array_t<float> {
            return py::array_t<float>(
                { MAX_ACTION_MEMORY }, { sizeof(float) }, m.action_history, py::cast(m)
            );
        })
        .def_readonly("is_escaping_b", &MonsterData::isEscapingB) 
        .def_readonly("half_dead", &MonsterData::halfDead) 
        .def_readonly("escape_next", &MonsterData::escapeNext)
        .def("__repr__", [](const MonsterData &m) {
            return "<MonsterData ID=" + std::to_string((int)m.id) + " HP=" + std::to_string((int)m.hp) + ">";
        });

    // --- ChoiceData (最复杂的嵌套) ---
    py::class_<ChoiceData>(m, "ChoiceData")
        .def_readonly("type", &ChoiceData::type)
        .def_readonly("source_idx", &ChoiceData::source_idx)
        .def_readonly("target_idx", &ChoiceData::target_idx)
        .def_readonly("reward_type_id_plus1", &ChoiceData::reward_type_id_plus1)
        .def_readonly("gc_idx1_plus1", &ChoiceData::gc_idx1_plus1)
        .def_readonly("gc_idx2_plus1", &ChoiceData::gc_idx2_plus1)
        .def_readonly("selected", &ChoiceData::selected)
        .def_readonly("multi_select_confirm", &ChoiceData::multi_select_confirm)
        .def_readonly("card", &ChoiceData::card)       // 嵌套 CardData
        .def_readonly("monster", &ChoiceData::monster) // 嵌套 MonsterData
        .def_readonly("is_end_turn", &ChoiceData::is_end_turn)
        .def_readonly("is_skipping_battle_card_select", &ChoiceData::is_skipping_battle_card_select)
        .def_readonly("relic_id_plus1", &ChoiceData::relic_id_plus1)
        .def_readonly("use_potion_id", &ChoiceData::use_potion_id)
        .def_readonly("potion_action", &ChoiceData::potion_action)
        .def("__repr__", [](const ChoiceData &c) {
            return "<ChoiceData Type=" + std::to_string((int)c.type) + ">";
        });

    // ==========================================
    // 2. ObservationState 上帝类绑定
    // ==========================================
    py::class_<ObservationState>(m, "ObservationState")
        .def(py::init<>())
        // --- A. 简单标量 (直接读写) ---
        .def_readwrite("screen_type_id", &ObservationState::screen_type_id)
        .def_readonly("card_select_type_id", &ObservationState::card_select_type_id)
        .def_readonly("phase", &ObservationState::phase)

        .def_readonly("input_state_id", &ObservationState::input_state_id)
        .def_readonly("card_select_task_id", &ObservationState::card_select_task_id)

        .def_readonly("lastRoom",&ObservationState::lastRoom)
        .def_readonly("curEvent",&ObservationState::curEvent)
        .def_readonly("curRoom",&ObservationState::curRoom)
        .def_readonly("character_id",&ObservationState::character_id)
        .def_readonly("ascension",&ObservationState::ascension)   // asc 
        .def_readonly("act",&ObservationState::act)      

        .def_readwrite("valid_card_count", &ObservationState::valid_card_count)
        .def_readwrite("monster_count", &ObservationState::monster_count)
        .def_readwrite("choice_count", &ObservationState::choice_count)
        

        .def_property("red_key", 
            [](ObservationState &o) { return o.global.named.red_key; },
            [](ObservationState &o, float v) { o.global.named.red_key = v; })
        .def_property("blue_key", 
            [](ObservationState &o) { return o.global.named.blue_key; },
            [](ObservationState &o, float v) { o.global.named.blue_key = v; })
        .def_property("green_key", 
            [](ObservationState &o) { return o.global.named.green_key; },
            [](ObservationState &o, float v) { o.global.named.green_key = v; })
        .def_property("hp", 
            [](ObservationState &o) { return o.global.named.hp; },
            [](ObservationState &o, float v) { o.global.named.hp = v; })
        .def_property("max_hp", 
            [](ObservationState &o) { return o.global.named.max_hp; },
            [](ObservationState &o, float v) { o.global.named.max_hp = v; })
        .def_property("gold_log", 
            [](ObservationState &o) { return o.global.named.gold_log; },
            [](ObservationState &o, float v) { o.global.named.gold_log = v; })
        .def_property("floor", 
            [](ObservationState &o) { return o.global.named.floor; },
            [](ObservationState &o, float v) { o.global.named.floor = v; })
        .def_property("energy_current", 
            [](ObservationState &o) { return o.global.named.energy_current; },
            [](ObservationState &o, float v) { o.global.named.energy_current = v; })
        .def_property("energy_max", 
            [](ObservationState &o) { return o.global.named.energy_max; },
            [](ObservationState &o, float v) { o.global.named.energy_max = v; })
        .def_property("block", 
            [](ObservationState &o) { return o.global.named.block; },
            [](ObservationState &o, float v) { o.global.named.block = v; })
        .def_property("turn_count", 
            [](ObservationState &o) { return o.global.named.turn_count; },
            [](ObservationState &o, float v) { o.global.named.turn_count = v; })
        
        // --- B. 全局特征 (Global Features) -> Tensor [64] ---
        .def_property_readonly("global_features", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                { MAX_GLOBAL_FEATURES }, 
                { sizeof(float) }, 
                o.global.as_array, 
                py::cast(o)
            );
        })

        // --- C. Player Buffs -> Tensor [87] ---
        .def_property_readonly("player_buffs", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                { PLAYER_BUFF_NUM }, 
                { sizeof(float) }, 
                o.player_buffs.layer_list, 
                py::cast(o)
            );
        })

        // --- D. Defect Orbs -> Tensor [60] ---
        .def_property_readonly("defect_orbs", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                { 60 }, 
                { sizeof(float) }, 
                o.defect, 
                py::cast(o)
            );
        })

        // --- E. Map Nodes -> Tensor [15, 7, 8] ---
        // MapNodeData 结构紧凑且全为 float，可以直接转 3D Tensor
        // 假设 MapNodeData 大小为 8个float (room, x, y, edges[3], burned, player)
        .def_property_readonly("burned_elite_position", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                {2}, 
                { sizeof(float) }, 
                o.burned_Elite_position, 
                py::cast(o)
            );
        })
        .def_property_readonly("player_position", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                {2}, 
                { sizeof(float) }, 
                o.player_position, 
                py::cast(o)
            );
        })
        .def_property_readonly("map_nodes", [](ObservationState &o) -> py::array_t<float> {
            // 确保 MapNodeData 内部全是 float 且无 padding
            const int feat_dim = sizeof(MapNodeData) / sizeof(float); // 应该是 8
            return py::array_t<float>(
                { MAP_HEIGHT, MAP_WIDTH, feat_dim },
                { sizeof(MapNodeData) * MAP_WIDTH, sizeof(MapNodeData), sizeof(float) },
                (float*)o.map_nodes.data(), 
                py::cast(o)
            );
        })

        // --- F. Cards -> Tensor [valid_card_count, FeatDim] ---
        .def_property_readonly("cards_matrix", [](ObservationState &o) -> py::array_t<float> {
            int count = (int)o.valid_card_count;
            if (count > MAX_CARDS) count = MAX_CARDS;
            const int feat_dim = sizeof(CardData) / sizeof(float);

            return py::array_t<float>(
                { count, feat_dim },
                { sizeof(CardData), sizeof(float) },
                (float*)o.all_cards.data(),
                py::cast(o)
            );
        })

        // --- G. Monsters (对象列表访问) ---
        // 因为 MonsterData 含有 bool，直接转 float 矩阵会内存错位，推荐用对象列表
        .def_property_readonly("monsters", [](ObservationState &o) {
            std::vector<MonsterData> ret;
            int count = (int)o.monster_count;
            if (count > MAX_MONSTERS) count = MAX_MONSTERS;
            for(int i=0; i<count; ++i) ret.push_back(o.monsters[i]);
            return ret;
        })

        // --- H. Potions -> Tensor [6] ---
        .def_property_readonly("potions", [](ObservationState &o) -> py::array_t<float> {
            return py::array_t<float>(
                { o.potion_count }, 
                { sizeof(float) }, 
                o.potions, 
                py::cast(o)
            );
        })
        .def_property_readonly("potion_capacity", [](ObservationState &o) {
            return o.potion_capacity;
        })

        // --- I. Relics -> Tensor [Count, 1] ---
        .def_property_readonly("relics", [](ObservationState &o) -> py::array_t<float> {
            int count = (int)o.relic_count;
            if (count > MAX_RELICS) count = MAX_RELICS;
            
            return py::array_t<float>(
                { count, 1 },
                { sizeof(RelicData), sizeof(float) },
                (float*)o.relics.data(),
                py::cast(o)
            );
        })

        // --- J. Choices (最复杂) ---
        // 提供对象列表访问，用于逻辑判断
        .def_property_readonly("choices", [](ObservationState &o) {
            std::vector<ChoiceData> ret;
            int count = (int)o.choice_count;
            if (count > MAX_CHOICES) count = MAX_CHOICES;
            for(int i=0; i<count; ++i) ret.push_back(o.choices[i]);
            return ret;
        })
        .def_readwrite("real_choice_idx", &ObservationState::real_choice_idx)
        ;
    
    py::enum_<sts::CharacterClass>(m, "CharacterClass")
        .value("IRONCLAD", sts::CharacterClass::IRONCLAD)
        .value("SILENT", sts::CharacterClass::SILENT)
        .value("DEFECT", sts::CharacterClass::DEFECT)
        .value("WATCHER", sts::CharacterClass::WATCHER)
        .export_values(); // 允许在 Python 中直接使用 CharacterClass.IRONCLAD

    py::class_<sts::GameContext>(m, "GameContext")
        .def_property_readonly("screenState", [](const sts::GameContext &self) {
            return static_cast<int>(self.screenState); // 强制转为 int 返回给 Python
        });
    py::class_<sts::BattleContext>(m, "BattleContext");

    py::class_<sts::RLSimulator>(m, "RLSimulator")
        .def(py::init<>()) // 绑定构造函数
        
        .def("reset", &sts::RLSimulator::reset, 
             py::arg("new_seed"), 
             py::arg("cc") = CharacterClass::IRONCLAD, 
             py::arg("ascension") = 0)
        
        .def("step", &sts::RLSimulator::step)
        .def("step_by_idx", &sts::RLSimulator::step_by_idx)
        .def("fillObservationState", &sts::RLSimulator::fillObservationState)
        .def("CollectData",&sts::RLSimulator::collect_data)
        #ifdef STS_PY_BINDING
        .def("get_observation_dict", &sts::RLSimulator::get_observation_dict)
        #endif
        .def_readonly("obstate", &sts::RLSimulator::obstate, py::return_value_policy::reference_internal)
        .def_readonly("in_battle", &sts::RLSimulator::in_battle)
        .def_readonly("bc", &sts::RLSimulator::bc, py::return_value_policy::reference_internal) 
        .def_readonly("gc", &sts::RLSimulator::currentGc_ptr, py::return_value_policy::reference_internal);

    py::class_<search::RLExpert3>(m, "RLExpert")
        .def(py::init<>())
        
        .def("plan_battle", &search::RLExpert3::plan_battle)
        .def("plan_out_of_combat", &search::RLExpert3::plan_out_of_combat)
        .def("plan_full_game", &search::RLExpert3::plan_full_game)

        .def("is_queue_empty", &search::RLExpert3::is_queue_empty)
        .def("pop_action", &search::RLExpert3::pop_action)
        .def_readwrite("simulation_count", &search::RLExpert3::simulationCountBase);

}

