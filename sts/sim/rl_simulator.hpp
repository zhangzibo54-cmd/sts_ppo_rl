#pragma once
#include "sts/sim/state_action_obs.hpp"
#include "sts/game/game_context.hpp"
#include "sts/combat/battle_context.hpp"
#include "sts/sim/search/battle_scum_searcher2.hpp"
#include "sts/sim/search/expert.hpp"
#include "sts/sim/search/action.hpp"
#include "sts/sim/game_action.hpp"  
#include "sts/sim/agents/scum_search_agent3.hpp"
#include <variant>
#include <array>

#ifdef STS_PY_BINDING
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#endif
#ifdef STS_PY_BINDING
namespace py = pybind11;
#endif
namespace sts {

    using AnyAction = std::variant<search::Action, search::GameAction>;
    class RLSimulator {
    public:
        GameContext* currentGc_ptr = nullptr;
        BattleContext bc;
        ObservationState obstate;
        bool in_battle = false;

        float last_hp;
        float last_floor;
        float last_gold;

        void reset(std::uint64_t new_seed, CharacterClass cc, int8_t ascension);
        std::pair<float, bool> step(std::array<int,16> action_encode);
        std::pair<float, bool> step_by_idx(int idx);
        void fillObservationState();
        #ifdef STS_PY_BINDING
        py::dict get_observation_dict();
        #endif
        void collect_data(std::array<int,16> action_encode);

};
    // for multi card selection, we let action_encode to be [type_plus1, src, tgt(for action), gtype_plus1, gidx1, gidx2(for game action) ,1,0,0,1,....,0,1,0(for multi select)] 
    // [1,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0] means select first card in single card select
    //[0,0,0,2,1,-1]
    AnyAction idxToBattleGameAction(std::array<int,16> action_encode);
} // namespace sts