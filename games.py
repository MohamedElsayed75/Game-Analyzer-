import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum

class GameType(Enum):
    NORMAL_FORM = "normal_form"
    EXTENSIVE_FORM = "extensive_form"

class Player:
    def __init__(self, name: str):
        self.name = name
        self.strategies = []
        self.payoffs = []

class NormalFormGame:
    def __init__(self, name: str, payoff_matrices: Dict, 
                 player_names: List[str], strategy_names: List[List[str]]):
        self.name = name
        self.game_type = GameType.NORMAL_FORM
        self.payoff_matrices = payoff_matrices  # Dict with player indices as keys
        self.player_names = player_names
        self.strategy_names = strategy_names
        self.n_players = len(player_names)
        
    def get_payoff(self, strategy_profile: Tuple) -> List[float]:
        return [self.payoff_matrices[i][strategy_profile] for i in range(self.n_players)]
    
    def get_matrix_shape(self):
        return tuple(len(strategies) for strategies in self.strategy_names)

# Predefined games
def create_prisoners_dilemma() -> NormalFormGame:
    payoff_matrices = {
        0: np.array([[-3, 0], [-5, -1]]),
        1: np.array([[-3, -5], [0, -1]])
    }
    return NormalFormGame(
        name="Prisoner's Dilemma",
        payoff_matrices=payoff_matrices,
        player_names=["Player 1", "Player 2"],
        strategy_names=[["Cooperate", "Defect"], ["Cooperate", "Defect"]]
    )

def create_battle_of_sexes() -> NormalFormGame:
    payoff_matrices = {
        0: np.array([[2, 0], [0, 1]]),
        1: np.array([[1, 0], [0, 2]])
    }
    return NormalFormGame(
        name="Battle of the Sexes",
        payoff_matrices=payoff_matrices,
        player_names=["Husband", "Wife"],
        strategy_names=[["Opera", "Football"], ["Opera", "Football"]]
    )

def create_matching_pennies() -> NormalFormGame:
    payoff_matrices = {
        0: np.array([[1, -1], [-1, 1]]),
        1: np.array([[-1, 1], [1, -1]])
    }
    return NormalFormGame(
        name="Matching Pennies",
        payoff_matrices=payoff_matrices,
        player_names=["Player 1", "Player 2"],
        strategy_names=[["Heads", "Tails"], ["Heads", "Tails"]]
    )

def create_stag_hunt() -> NormalFormGame:
    payoff_matrices = {
        0: np.array([[4, 0], [3, 2]]),
        1: np.array([[4, 3], [0, 2]])
    }
    return NormalFormGame(
        name="Stag Hunt",
        payoff_matrices=payoff_matrices,
        player_names=["Hunter 1", "Hunter 2"],
        strategy_names=[["Stag", "Hare"], ["Stag", "Hare"]]
    )


def create_custom_game(payoffs_1: List[List[float]], 
                       payoffs_2: List[List[float]],
                       player_names: List[str],
                       strategy_names: List[List[str]]) -> NormalFormGame:
    payoff_matrices = {
        0: np.array(payoffs_1),
        1: np.array(payoffs_2)
    }
    return NormalFormGame(
        name="Custom Game",
        payoff_matrices=payoff_matrices,
        player_names=player_names,
        strategy_names=strategy_names
    )