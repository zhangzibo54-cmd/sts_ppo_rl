//
// Created by keega on 9/19/2021.
//

#ifndef STS_LIGHTSPEED_RLExpert3_H
#define STS_LIGHTSPEED_RLExpert3_H

#include <sts/game/game_context.hpp>
#include <sts/sim/search/action.hpp>
#include <sts/sim/game_action.hpp>
#include <sts/sim/state_action_obs.hpp>
#include <sts/sim/rl_simulator.hpp>

#include <memory>
#include <random>
#include <deque>
#include <array>
#include <variant>

namespace sts::search {

    class BattleScumSearcher2;
    

    struct RLExpert3 {
        std::int64_t simulationCountTotal;
        std::vector<int> gameActionHistory;
        GameContext* currentGc = nullptr;
        ObservationState Obstate; 
        std::deque<std::array<int,16>> action_queue;

        int stepCount = 0;
        bool paused = false;
        bool pauseOnCardReward = false;

        bool printActions = false;
        bool printLogs = false;

        int simulationCountBase = 50000;
        double bossSimulationMultiplier = 3;
        int stepsNoSolution = 5;
        int stepsWithSolution = 15;

        std::default_random_engine rng;


        // public interface
        RLExpert3() {}
        void actionToEncode(const AnyAction &a, std::array<int,16> &action_encode);
        void plan_battle(const BattleContext &source_bc);
        void plan_out_of_combat(const GameContext &source_gc);
        void plan_full_game(const GameContext &source_gc);
        void playout(GameContext &gc);

        std::array<int, 16> pop_action() {
            if (action_queue.empty()) {
                std::array<int, 16> empty; empty.fill(0); return empty;
            }
            auto act = action_queue.front();
            action_queue.pop_front();
            return act;
        }

        bool is_queue_empty() const { return action_queue.empty(); }
        // private methods
        void playoutBattle(BattleContext &bc);

        void takeAction(GameContext &gc, GameAction a);
        void takeAction(BattleContext &bc, Action a);

        void stepThroughSolution(BattleContext &bc, std::vector<search::Action> &actions);
        void stepThroughSearchTree(BattleContext &bc, const search::BattleScumSearcher2 &s);

        void stepOutOfCombatPolicy(GameContext &gc);
        void cardSelectPolicy(GameContext &gc);
        void stepEventPolicy(GameContext &gc);
        void stepRandom(GameContext &gc);
        void stepRewardsPolicy(GameContext &gc);
        void weightedCardRewardPolicy(GameContext &gc);
    };

}


#endif //STS_LIGHTSPEED_RLExpert3_H
