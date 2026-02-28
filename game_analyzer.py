import numpy as np
import nashpy as nash
from scipy.optimize import linprog
from typing import List, Tuple, Dict, Set, Optional
from games import NormalFormGame

class GameAnalyzer:
    def __init__(self, game: NormalFormGame):
        self.game = game
        
    def find_nash_equilibria(self) -> List[Tuple]:
        # Uses nashpy to find all mixed/pure equilibria
        payoff_matrix_1 = self.game.payoff_matrices[0]
        payoff_matrix_2 = self.game.payoff_matrices[1]
        
        nash_game = nash.Game(payoff_matrix_1, payoff_matrix_2)
        equilibria = list(nash_game.support_enumeration())
        
        results = []
        for eq in equilibria:
            p1_strat = list(eq[0])
            p2_strat = list(eq[1])
            results.append((p1_strat, p2_strat))
        return results
    
    def find_pure_nash_equilibria(self) -> List[Tuple[int, int]]:
        pure_equilibria = []
        n_rows, n_cols = self.game.get_matrix_shape()
        
        for i in range(n_rows):
            for j in range(n_cols):
                payoff_i = self.game.payoff_matrices[0][i, j]
                payoff_j = self.game.payoff_matrices[1][i, j]
                
                # Check if this is the best row for P1 given column j
                player1_best = True
                for k in range(n_rows):
                    if self.game.payoff_matrices[0][k, j] > payoff_i:
                        player1_best = False
                        break
                
                # Check if this is the best column for P2 given row i
                player2_best = True
                for l in range(n_cols):
                    if self.game.payoff_matrices[1][i, l] > payoff_j:
                        player2_best = False
                        break
                
                if player1_best and player2_best:
                    pure_equilibria.append((i, j))
        return pure_equilibria
    
    def find_dominated_strategies(self) -> Dict[int, List[int]]:
        """
        Returns strategies strictly dominated by either a pure strategy OR a mixed strategy.
        Checks pure first (fast), then mixed (slow) if no pure dominator is found.
        """
        dominated = {0: [], 1: []}
        n_rows, n_cols = self.game.get_matrix_shape()
        
        # --- Check Player 1 (Rows) ---
        for i in range(n_rows):
            is_dominated = False
            
            # 1. Pure Strategy Check
            for k in range(n_rows):
                if i != k:
                    dominates = True
                    for j in range(n_cols):
                        if self.game.payoff_matrices[0][i, j] >= self.game.payoff_matrices[0][k, j]:
                            dominates = False
                            break
                    if dominates:
                        is_dominated = True
                        break
            
            # 2. Mixed Strategy Check (Fallback)
            if not is_dominated:
                # Check if 'i' is dominated by a mix of all other rows
                other_rows = [k for k in range(n_rows) if k != i]
                # We use the full matrix for P1
                if self._is_mixed_dominated(i, other_rows, 
                                            self.game.payoff_matrices[0], 
                                            is_row_player=True):
                    is_dominated = True
            
            if is_dominated:
                dominated[0].append(i)
        
        # --- Check Player 2 (Columns) ---
        for j in range(n_cols):
            is_dominated = False
            
            # 1. Pure Strategy Check
            for l in range(n_cols):
                if j != l:
                    dominates = True
                    for i in range(n_rows):
                        if self.game.payoff_matrices[1][i, j] >= self.game.payoff_matrices[1][i, l]:
                            dominates = False
                            break
                    if dominates:
                        is_dominated = True
                        break
            
            # 2. Mixed Strategy Check (Fallback)
            if not is_dominated:
                other_cols = [l for l in range(n_cols) if l != j]
                # We use the full matrix for P2 (columns want to MAXIMIZE index 1)
                if self._is_mixed_dominated(j, other_cols, 
                                            self.game.payoff_matrices[1], 
                                            is_row_player=False):
                    is_dominated = True
            
            if is_dominated:
                dominated[1].append(j)
        
        return dominated
    
    def find_best_responses(self, player_idx: int, opponent_strategy: List[float]) -> List[int]:
        payoffs = self.game.payoff_matrices[player_idx]
        n_strategies = payoffs.shape[0] if player_idx == 0 else payoffs.shape[1]
        
        expected_payoffs = []
        for i in range(n_strategies):
            if player_idx == 0:  # Row player
                expected = np.dot(payoffs[i, :], opponent_strategy)
            else:  # Column player
                expected = np.dot(payoffs[:, i], opponent_strategy)
            expected_payoffs.append(expected)
        
        max_payoff = max(expected_payoffs)
        # Use np.isclose for float comparison safety
        return [i for i, payoff in enumerate(expected_payoffs) if np.isclose(payoff, max_payoff)]
    
    def calculate_expected_payoff(self, strategy_profile: Tuple[List[float], List[float]]) -> List[float]:
        p1_strat, p2_strat = strategy_profile
        payoff_1 = np.dot(p1_strat, np.dot(self.game.payoff_matrices[0], p2_strat))
        payoff_2 = np.dot(p1_strat, np.dot(self.game.payoff_matrices[1], p2_strat))
        return [payoff_1, payoff_2]

    def _is_mixed_dominated(self, candidate_idx: int, other_indices: List[int], 
                           payoff_matrix: np.ndarray, is_row_player: bool) -> bool:
        """
        Helper function: Checks if strategy 'candidate_idx' is strictly dominated by a mix of 'other_indices'.
        """
        if not other_indices:
            return False

        if is_row_player:
            # Row logic
            num_strategies = len(other_indices)
            num_opponent_strategies = payoff_matrix.shape[1]
            
            # Objective: 0 (feasibility only)
            c = [0] * num_strategies
            
            # Constraints: sum(p_k * A[k,j]) > A[i,j]
            # rewritten as: sum(-p_k * A[k,j]) <= -A[i,j] - epsilon
            A_ub = []
            b_ub = []
            epsilon = 1e-4
            
            for col_j in range(num_opponent_strategies):
                constraint_row = []
                for other_idx in other_indices:
                    constraint_row.append(-payoff_matrix[other_idx, col_j])
                A_ub.append(constraint_row)
                b_ub.append(-payoff_matrix[candidate_idx, col_j] - epsilon)
                
            # Equality: Sum(p) = 1
            A_eq = [[1] * num_strategies]
            b_eq = [1]
            bounds = [(0, 1) for _ in range(num_strategies)]
            
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
            return res.success
        else:
            # Column logic: Transpose matrix so columns become rows
            return self._is_mixed_dominated(candidate_idx, other_indices, payoff_matrix.T, True)

    def find_rationalizable_strategies(self) -> Dict[int, List[int]]:
        n_rows, n_cols = self.game.get_matrix_shape()
        remaining_rows = set(range(n_rows))
        remaining_cols = set(range(n_cols))
        
        changed = True
        
        while changed and (len(remaining_rows) > 1 or len(remaining_cols) > 1):
            changed = False
            
            # --- Prune Rows ---
            rows_to_remove = set()
            current_rows = list(remaining_rows)
            
            for i in current_rows:
                # 1. Pure Check
                is_pure_dominated = False
                for k in current_rows:
                    if i != k:
                        dominates = True
                        for j in remaining_cols:
                            if self.game.payoff_matrices[0][i, j] >= self.game.payoff_matrices[0][k, j]:
                                dominated = False
                                break
                        if dominated:
                            is_pure_dominated = True
                            break
                
                if is_pure_dominated:
                    rows_to_remove.add(i)
                    changed = True
                else:
                    # 2. Mixed Check
                    other_rows = [r for r in current_rows if r != i]
                    # Pass ONLY the columns that remain active
                    sliced_matrix = self.game.payoff_matrices[0][:, list(remaining_cols)]
                    
                    if self._is_mixed_dominated(i, other_rows, sliced_matrix, is_row_player=True):
                        rows_to_remove.add(i)
                        changed = True

            remaining_rows -= rows_to_remove
            
            # --- Prune Columns ---
            cols_to_remove = set()
            current_cols = list(remaining_cols)
            
            for j in current_cols:
                # 1. Pure Check
                is_pure_dominated = False
                for l in current_cols:
                    if j != l:
                        dominates = True
                        for i in remaining_rows:
                            if self.game.payoff_matrices[1][i, j] >= self.game.payoff_matrices[1][i, l]:
                                dominated = False
                                break
                        if dominated:
                            is_pure_dominated = True
                            break
                
                if is_pure_dominated:
                    cols_to_remove.add(j)
                    changed = True
                else:
                    # 2. Mixed Check
                    other_cols = [c for c in current_cols if c != j]
                    # Pass ONLY the rows that remain active
                    sliced_matrix = self.game.payoff_matrices[1][list(remaining_rows), :]
                    
                    if self._is_mixed_dominated(j, other_cols, sliced_matrix, is_row_player=False):
                        cols_to_remove.add(j)
                        changed = True
            
            remaining_cols -= cols_to_remove
        
        return {
            0: sorted(list(remaining_rows)),
            1: sorted(list(remaining_cols))
        }
