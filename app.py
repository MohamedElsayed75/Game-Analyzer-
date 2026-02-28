import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

from games import (
    create_prisoners_dilemma,
    create_battle_of_sexes,
    create_matching_pennies,
    create_stag_hunt,
    create_custom_game,
    NormalFormGame
)
from game_analyzer import GameAnalyzer
from visualization import GameVisualizer

# Page configuration
st.set_page_config(
    page_title="Game Theory Analyzer",
    page_icon="🎮",
    layout="wide"
)

# Title and description
st.title("Game Theory Analyzer")
st.markdown("""
This interactive tool analyzes various game theory concepts including:
- Normal Form and Extensive Form games
- Pure and Mixed Strategies
- Nash Equilibria
- Dominated Strategies
- Best Responses
- Rationalizable Strategies
""")

# Sidebar for game selection
st.sidebar.header("Game Selection")

# Game selection
game_options = {
    "Prisoner's Dilemma": create_prisoners_dilemma(),
    "Battle of the Sexes": create_battle_of_sexes(),
    "Matching Pennies": create_matching_pennies(),
    "Stag Hunt": create_stag_hunt(),
    "Custom Game (3x3)": None
}

selected_game_name = st.sidebar.selectbox(
    "Choose a game:",
    list(game_options.keys())
)

# Custom game configuration
if selected_game_name == "Custom Game (3x3)":
    st.sidebar.subheader("3x3 Custom Game Configuration")
    
    # Player names
    player1_name = st.sidebar.text_input("Player 1 Name", "Player 1")
    player2_name = st.sidebar.text_input("Player 2 Name", "Player 2")
    
    # Strategy names
    st.sidebar.subheader("Strategy Names")
    col_s1, col_s2 = st.sidebar.columns(2)
    with col_s1:
        p1_s1 = st.text_input("P1 Strat 1", "Strategy A")
        p1_s2 = st.text_input("P1 Strat 2", "Strategy B")
        p1_s3 = st.text_input("P1 Strat 3", "Strategy C")
    with col_s2:
        p2_s1 = st.text_input("P2 Strat 1", "Strategy X")
        p2_s2 = st.text_input("P2 Strat 2", "Strategy Y")
        p2_s3 = st.text_input("P2 Strat 3", "Strategy Z")
    
    # Payoff matrix input
    st.sidebar.subheader("Payoffs (Row, Col)")
    
    # We need 9 cells for P1 and 9 for P2. 
    # Let's organize by Row Strategy to make it readable
    
    # Row 1
    with st.sidebar.expander(f"Payoffs for {p1_s1}", expanded=True):
        c1, c2, c3 = st.columns(3)
        p1_11 = c1.number_input(f"P1 ({p1_s1},{p2_s1})", value=1.0)
        p2_11 = c1.number_input(f"P2 ({p1_s1},{p2_s1})", value=1.0)
        
        p1_12 = c2.number_input(f"P1 ({p1_s1},{p2_s2})", value=0.0)
        p2_12 = c2.number_input(f"P2 ({p1_s1},{p2_s2})", value=0.0)
        
        p1_13 = c3.number_input(f"P1 ({p1_s1},{p2_s3})", value=0.0)
        p2_13 = c3.number_input(f"P2 ({p1_s1},{p2_s3})", value=0.0)

    # Row 2
    with st.sidebar.expander(f"Payoffs for {p1_s2}"):
        c1, c2, c3 = st.columns(3)
        p1_21 = c1.number_input(f"P1 ({p1_s2},{p2_s1})", value=0.0)
        p2_21 = c1.number_input(f"P2 ({p1_s2},{p2_s1})", value=0.0)
        
        p1_22 = c2.number_input(f"P1 ({p1_s2},{p2_s2})", value=1.0)
        p2_22 = c2.number_input(f"P2 ({p1_s2},{p2_s2})", value=1.0)
        
        p1_23 = c3.number_input(f"P1 ({p1_s2},{p2_s3})", value=0.0)
        p2_23 = c3.number_input(f"P2 ({p1_s2},{p2_s3})", value=0.0)

    # Row 3
    with st.sidebar.expander(f"Payoffs for {p1_s3}"):
        c1, c2, c3 = st.columns(3)
        p1_31 = c1.number_input(f"P1 ({p1_s3},{p2_s1})", value=0.0)
        p2_31 = c1.number_input(f"P2 ({p1_s3},{p2_s1})", value=0.0)
        
        p1_32 = c2.number_input(f"P1 ({p1_s3},{p2_s2})", value=0.0)
        p2_32 = c2.number_input(f"P2 ({p1_s3},{p2_s2})", value=0.0)
        
        p1_33 = c3.number_input(f"P1 ({p1_s3},{p2_s3})", value=1.0)
        p2_33 = c3.number_input(f"P2 ({p1_s3},{p2_s3})", value=1.0)
    
    game = create_custom_game(
        [[p1_11, p1_12, p1_13], [p1_21, p1_22, p1_23], [p1_31, p1_32, p1_33]],
        [[p2_11, p2_12, p2_13], [p2_21, p2_22, p2_23], [p2_31, p2_32, p2_33]],
        [player1_name, player2_name],
        [[p1_s1, p1_s2, p1_s3], [p2_s1, p2_s2, p2_s3]]
    )
else:
    game = game_options[selected_game_name]

# Initialize analyzer
analyzer = GameAnalyzer(game)

# Main content area
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Game Representation", 
    "Strategy Analysis",
    "Nash Equilibria",
    "Interactive Analysis",
    "Visualizations"
])

# Tab 1: Game Representation
with tab1:
    st.header("Game Representation")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Normal Form")
        
        # Display payoff matrix
        fig = GameVisualizer.plot_payoff_matrix(game)
        st.pyplot(fig)
        
        # Payoff matrix as table
        st.subheader("Payoff Matrix Table")
        n_rows, n_cols = game.get_matrix_shape()
        data = []
        
        for i in range(n_rows):
            for j in range(n_cols):
                payoff_1 = game.payoff_matrices[0][i, j]
                payoff_2 = game.payoff_matrices[1][i, j]
                data.append({
                    game.player_names[0]: game.strategy_names[0][i],
                    game.player_names[1]: game.strategy_names[1][j],
                    f"{game.player_names[0]} Payoff": payoff_1,
                    f"{game.player_names[1]} Payoff": payoff_2,
                    "Outcome": f"({payoff_1}, {payoff_2})"
                })
        
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True)
    
        with col2:
            st.subheader("Extensive Form")
            st.markdown("""
            **Game Tree Representation:**
            Nodes represent decision points, edges represent actions.
            """)

            # Display extensive form tree - Now dynamic for any size!
            fig_tree = GameVisualizer.create_extensive_form_tree(
                game.name, 
                custom_game=game
            )
            st.pyplot(fig_tree, use_container_width=True)

# Tab 2: Strategy Analysis
with tab2:
    st.header("Strategy Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dominated Strategies")
        dominated = analyzer.find_dominated_strategies()
        
        for player_idx in [0, 1]:
            player_name = game.player_names[player_idx]
            strategies = game.strategy_names[player_idx]
            dominated_indices = dominated[player_idx]
            
            if dominated_indices:
                dominated_names = [strategies[i] for i in dominated_indices]
                st.markdown(f"**{player_name}** has dominated strategies: {', '.join(dominated_names)}")
            else:
                st.markdown(f"**{player_name}** has no dominated strategies")
        
        st.subheader("Rationalizable Strategies")
        rationalizable = analyzer.find_rationalizable_strategies()
        
        for player_idx in [0, 1]:
            player_name = game.player_names[player_idx]
            strategies = game.strategy_names[player_idx]
            rationalizable_indices = rationalizable[player_idx]
            
            rationalizable_names = [strategies[i] for i in rationalizable_indices]
            st.markdown(f"**{player_name}** rationalizable strategies: {', '.join(rationalizable_names)}")
    
    with col2:
        st.subheader("Best Response & Mixed Strategies")
        st.info("Assign weights to strategies to create a mixed strategy. The system will normalize them to sum to 1.0.")
        
        col_a, col_b = st.columns(2)
        
        # --- Helper for dynamic strategy input ---
    def strategy_weight_input(player_idx, player_name, strategies):
        st.markdown(f"**{player_name}'s Mixed Strategy**")
        
        # CASE 1: Exactly 2 Strategies (Use the clean single-slider approach)
        if len(strategies) == 2:
            prob_strat_1 = st.slider(
                f"Probability of {strategies[0]} (vs {strategies[1]})",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
                key=f"slider_{player_idx}"
            )
            probs = [prob_strat_1, 1.0 - prob_strat_1]
            
            # Display explicit percentages
            st.caption(f"{strategies[0]}: {probs[0]:.2f}, {strategies[1]}: {probs[1]:.2f}")
            return probs

        # CASE 2: More than 2 Strategies (Use weights)
        else:
            weights = []
            st.caption("Adjust weights to set probabilities:")
            
            for i, strat in enumerate(strategies):
                w = st.slider(
                    f"Weight for {strat}", 
                    min_value=0.0, 
                    max_value=100.0, 
                    value=50.0, 
                    step=1.0, 
                    key=f"w_slider_{player_idx}_{i}"
                )
                weights.append(w)
            
            total = sum(weights)
            if total == 0:
                probs = [1.0/len(strategies)] * len(strategies) # Default to equal if all 0
            else:
                probs = [w/total for w in weights]
            
            # Show the resulting normalized probabilities
            st.info(f"Normalized: {['{:.2f}'.format(p) for p in probs]}")
            return probs

    with col_a:
        # Input Player 2's strategy to find Player 1's best response
        p2_probs = strategy_weight_input(1, game.player_names[1], game.strategy_names[1])
        
        # Calculate best response for player 1
        br_p1 = analyzer.find_best_responses(0, p2_probs)
        br_names = [game.strategy_names[0][i] for i in br_p1]
        st.markdown(f"**{game.player_names[0]}'s Best Response:** {', '.join(br_names)}")
    
    with col_b:
        # Input Player 1's strategy to find Player 2's best response
        p1_probs = strategy_weight_input(0, game.player_names[0], game.strategy_names[0])
        
        # Calculate best response for player 2
        br_p2 = analyzer.find_best_responses(1, p1_probs)
        br_names = [game.strategy_names[1][i] for i in br_p2]
        st.markdown(f"**{game.player_names[1]}'s Best Response:** {', '.join(br_names)}")
    
    # Expected payoff calculation
    st.subheader("Expected Payoff Calculator")
    mixed_strategy = (p1_probs, p2_probs)
    expected_payoffs = analyzer.calculate_expected_payoff(mixed_strategy)
    
    st.markdown(f"""
    **Expected Payoffs:**
    - {game.player_names[0]}: {expected_payoffs[0]:.3f}
    - {game.player_names[1]}: {expected_payoffs[1]:.3f}
    """)

# Tab 3: Nash Equilibria
with tab3:
    st.header("Nash Equilibria Analysis")
    
    # Find all equilibria
    nash_equilibria = analyzer.find_nash_equilibria()
    pure_nash = analyzer.find_pure_nash_equilibria()
    pure_nash_flag = False
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Pure Strategy Nash Equilibria")
        
        if pure_nash:
            for i, (row_idx, col_idx) in enumerate(pure_nash, 1):
                p1_strat = game.strategy_names[0][row_idx]
                p2_strat = game.strategy_names[1][col_idx]
                payoff_1 = game.payoff_matrices[0][row_idx, col_idx]
                payoff_2 = game.payoff_matrices[1][row_idx, col_idx]
                
                st.markdown(f"""
                **Equilibrium {i}:**
                - {game.player_names[0]}: {p1_strat}
                - {game.player_names[1]}: {p2_strat}
                - Payoffs: ({payoff_1}, {payoff_2})
                """)
                pure_nash_flag = True
        else:
            st.markdown("**No pure strategy Nash equilibria found**")
    
with col2:
    st.subheader("Mixed Strategy Nash Equilibria")

    if nash_equilibria:
        for i, (p1_mixed, p2_mixed) in enumerate(nash_equilibria, 1):

            # Skip effectively pure strategies
            is_pure = (max(p1_mixed) > 0.99) and (max(p2_mixed) > 0.99)
            if is_pure:
                continue

            p1_str = ", ".join(
                f"{game.strategy_names[0][j]}: {prob:.2f}"
                for j, prob in enumerate(p1_mixed) if prob > 0.01
            )

            p2_str = ", ".join(
                f"{game.strategy_names[1][j]}: {prob:.2f}"
                for j, prob in enumerate(p2_mixed) if prob > 0.01
            )

            expected = analyzer.calculate_expected_payoff((p1_mixed, p2_mixed))

            st.markdown(f"""
            **Mixed Equilibrium {i}:**
            - {game.player_names[0]}: [{p1_str}]
            - {game.player_names[1]}: [{p2_str}]
            - Expected Payoffs: ({expected[0]:.2f}, {expected[1]:.2f})
            """)
    else:
        st.markdown("**No mixed strategy Nash equilibria found**")


# Tab 4: Interactive Analysis
with tab4:
    st.header("Interactive Game Analysis")
    
    # Strategy simulator
    st.subheader("Strategy Simulator")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"### {game.player_names[0]}'s Strategy")
        p1_choice = st.radio(
            f"{game.player_names[0]} chooses:",
            game.strategy_names[0],
            horizontal=True
        )
        p1_idx = game.strategy_names[0].index(p1_choice)
    
    with col2:
        st.markdown(f"### {game.player_names[1]}'s Strategy")
        p2_choice = st.radio(
            f"{game.player_names[1]} chooses:",
            game.strategy_names[1],
            horizontal=True
        )
        p2_idx = game.strategy_names[1].index(p2_choice)
    
    # Calculate payoffs
    payoff_1 = game.payoff_matrices[0][p1_idx, p2_idx]
    payoff_2 = game.payoff_matrices[1][p1_idx, p2_idx]
    
    st.markdown("---")
    st.markdown(f"### Results")
    
    result_col1, result_col2, result_col3 = st.columns(3)
    
    with result_col1:
        st.metric(
            label=f"{game.player_names[0]}'s Payoff",
            value=f"{payoff_1:.1f}",
        )
    
    with result_col2:
        st.metric(
            label=f"{game.player_names[1]}'s Payoff",
            value=f"{payoff_2:.1f}",
        )
    
    with result_col3:
        total_payoff = payoff_1 + payoff_2
        st.metric(
            label="Total Payoff",
            value=f"{total_payoff:.1f}",
        )
    
    # Check if this is a Nash equilibrium
    is_nash = False
    for row_idx, col_idx in pure_nash:
        if row_idx == p1_idx and col_idx == p2_idx:
            is_nash = True
            break
    
    if is_nash:
        st.success("This is a Nash Equilibrium!")
    else:
        st.warning("This is NOT a Nash Equilibrium")
        
        # Show why not
        st.markdown("**Why not a Nash Equilibrium?**")
        
        # Check player 1's best response against P2's current move
        p2_pure_strat = [0.0] * len(game.strategy_names[1])
        p2_pure_strat[p2_idx] = 1.0
        best_response_p1 = analyzer.find_best_responses(0, p2_pure_strat)
        
        if p1_idx not in best_response_p1:
            better_strat = game.strategy_names[0][best_response_p1[0]]
            st.markdown(f"- {game.player_names[0]} would prefer to play **{better_strat}**")
        
        # Check player 2's best response against P1's current move
        p1_pure_strat = [0.0] * len(game.strategy_names[0])
        p1_pure_strat[p1_idx] = 1.0
        best_response_p2 = analyzer.find_best_responses(1, p1_pure_strat)
        
        if p2_idx not in best_response_p2:
            better_strat = game.strategy_names[1][best_response_p2[0]]
            st.markdown(f"- {game.player_names[1]} would prefer to play **{better_strat}**")

# Tab 5: Visualizations
with tab5:
    st.header("Interactive Visualizations")
    
    # Interactive payoff matrix
    st.subheader("Interactive Payoff Matrix")
    fig_interactive = GameVisualizer.create_interactive_payoff_plot(game)
    st.plotly_chart(fig_interactive, use_container_width=True)

if __name__ == "__main__":
    pass