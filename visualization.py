import matplotlib.pyplot as plt
import plotly.graph_objects as go
import networkx as nx
import numpy as np
from typing import List, Tuple, Dict, Optional
from games import NormalFormGame

class GameVisualizer:
    @staticmethod
    def plot_payoff_matrix(game: NormalFormGame, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        n_rows, n_cols = game.get_matrix_shape()
        
        # Create data for heatmap
        data = []
        for i in range(n_rows):
            row = []
            for j in range(n_cols):
                payoff_1 = game.payoff_matrices[0][i, j]
                payoff_2 = game.payoff_matrices[1][i, j]
                row.append(f"{payoff_1}, {payoff_2}")
            data.append(row)
        
        # Create heatmap
        im = ax.imshow(np.zeros((n_rows, n_cols)), cmap='YlOrRd', alpha=0.3)
        
        # Add text annotations
        for i in range(n_rows):
            for j in range(n_cols):
                text = ax.text(j, i, data[i][j],
                             ha="center", va="center", color="black",
                             fontsize=10, fontweight='bold')
        
        # Set labels
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.set_xticklabels(game.strategy_names[1])
        ax.set_yticklabels(game.strategy_names[0])
        ax.set_xlabel(f"{game.player_names[1]}'s Strategies")
        ax.set_ylabel(f"{game.player_names[0]}'s Strategies")
        ax.set_title(f"{game.name} - Payoff Matrix")
        
        plt.tight_layout()
        return ax.figure
    
    @staticmethod
    def create_extensive_form_tree(game_name: str, custom_game: Optional[NormalFormGame] = None):
        """Dynamic Extensive Form Creator for NxM games"""
        
        # Determine which game to visualize
        target_game = custom_game
        if target_game is None:
            # We need to access the game data somehow if it's predefined
            # In a real app, passing the object is better, but here we'll rely on the structure passed or re-create
            # For this specific implementation, app.py calls this with custom_game=game for all cases usually
            pass

        # Since app.py passes the game object as 'custom_game' even for predefined games (in the fix below),
        # we will use custom_game as the source of truth.
        if custom_game is None:
             return plt.figure() # Fallback

        p1_name = custom_game.player_names[0]
        p2_name = custom_game.player_names[1]
        p1_strats = custom_game.strategy_names[0]
        p2_strats = custom_game.strategy_names[1]
        n_p1 = len(p1_strats)
        n_p2 = len(p2_strats)
        
        # Graph initialization
        G = nx.DiGraph()
        pos = {}
        labels = {}
        edge_labels = {}
        
        # Root Node
        root = "root"
        G.add_node(root)
        pos[root] = (0, 2)
        labels[root] = f"Start\n{p1_name}"
        
        # Level 1 Nodes (Player 1 moves)
        # Spread x from -4 to 4
        x_spread_p1 = np.linspace(-4, 4, n_p1)
        
        for i, strat1 in enumerate(p1_strats):
            node_p1 = f"P1_{i}"
            G.add_edge(root, node_p1)
            
            # Position
            pos[node_p1] = (x_spread_p1[i], 1)
            labels[node_p1] = p2_name
            edge_labels[(root, node_p1)] = strat1
            
            # Level 2 Nodes (Player 2 moves -> Terminal)
            # Spread children centered around parent x
            # We calculate a mini-spread for the children
            width_per_parent = 8.0 / n_p1
            x_start = x_spread_p1[i] - (width_per_parent/2) + (width_per_parent/(n_p2+1))
            x_end = x_spread_p1[i] + (width_per_parent/2) - (width_per_parent/(n_p2+1))
            x_spread_p2 = np.linspace(x_start, x_end, n_p2)
            
            if n_p2 == 1: x_spread_p2 = [x_spread_p1[i]] # Handle single strategy edge case

            for j, strat2 in enumerate(p2_strats):
                node_term = f"T_{i}_{j}"
                G.add_edge(node_p1, node_term)
                
                pos[node_term] = (x_spread_p2[j], 0)
                
                payoff1 = custom_game.payoff_matrices[0][i, j]
                payoff2 = custom_game.payoff_matrices[1][i, j]
                labels[node_term] = f"({payoff1},{payoff2})"
                edge_labels[(node_p1, node_term)] = strat2

        # Drawing
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle='-|>', arrowsize=20)
        
        # Draw nodes
        # Color root and P1 nodes distinct from terminals
        internal_nodes = [n for n in G.nodes() if not n.startswith('T_')]
        terminal_nodes = [n for n in G.nodes() if n.startswith('T_')]
        
        nx.draw_networkx_nodes(G, pos, nodelist=internal_nodes, node_color='lightblue', node_size=2000, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=terminal_nodes, node_color='lightgreen', node_size=1500, ax=ax)
        
        # Draw Labels
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=9)
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=8)
        
        ax.set_title(f"{custom_game.name} - Extensive Form", fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        
        return fig
        
    @staticmethod
    def create_interactive_payoff_plot(game: NormalFormGame):
        n_rows, n_cols = game.get_matrix_shape()
        
        # Create heatmap data
        data = []
        annotations = []
        
        for i in range(n_rows):
            for j in range(n_cols):
                payoff_1 = game.payoff_matrices[0][i, j]
                payoff_2 = game.payoff_matrices[1][i, j]
                data.append([i, j, (payoff_1 + payoff_2) / 2])  # Average payoff
                annotations.append(
                    dict(
                        x=j,
                        y=i,
                        text=f"{payoff_1}, {payoff_2}",
                        showarrow=False,
                        font=dict(color="black", size=12)
                    )
                )
        
        fig = go.Figure(data=go.Heatmap(
            z=np.array([d[2] for d in data]).reshape(n_rows, n_cols),
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Avg Payoff")
        ))
        
        fig.update_layout(
            title=f"{game.name} - Interactive Payoff Matrix",
            xaxis=dict(
                title=f"{game.player_names[1]}'s Strategies",
                ticktext=game.strategy_names[1],
                tickvals=list(range(n_cols))
            ),
            yaxis=dict(
                title=f"{game.player_names[0]}'s Strategies",
                ticktext=game.strategy_names[0],
                tickvals=list(range(n_rows)),
                autorange='reversed'
            ),
            annotations=annotations
        )
        
        return fig