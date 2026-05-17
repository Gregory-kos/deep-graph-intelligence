import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import os

def visualize():
    print("Loading graph data for visualization...")
    if not os.path.exists('processed/graph_metrics.csv'):
        print("Error: Run 02_network_analysis.py first.")
        return

    results = pd.read_csv('processed/graph_metrics.csv')
    
    # Load a small subgraph for visualization (plotting 7k nodes is slow and messy)
    # We'll take the top 500 nodes by PageRank and their connections
    top_nodes = results.sort_values(by='multiplier', ascending=False).head(200)['node_id'].tolist()
    
    # To build the subgraph, we need the original edges
    import torch
    data = torch.load('processed/graph_data.pt', weights_only=False)
    edge_index = data.edge_index.numpy()
    
    G_full = nx.Graph()
    G_full.add_edges_from(edge_index.T)
    G_sub = G_full.subgraph(top_nodes)

    print(f"Generating layout for {len(G_sub)} nodes...")
    pos = nx.spring_layout(G_sub, seed=42)

    # 1. Matplotlib Static Visualization
    plt.figure(figsize=(12, 8))
    communities = [results[results['node_id'] == node]['community'].values[0] for node in G_sub.nodes()]
    
    nx.draw_networkx_nodes(G_sub, pos, node_size=50, node_color=communities, cmap=plt.cm.jet)
    nx.draw_networkx_edges(G_sub, pos, alpha=0.2)
    plt.title("Social Network Subgraph: Top 200 Influencers by Community")
    plt.axis('off')
    plt.savefig('processed/subgraph_communities.png')
    print("Static visualization saved to processed/subgraph_communities.png")

    # 2. Plotly Interactive Visualization (Optional but impressive for MSc)
    edge_x = []
    edge_y = []
    for edge in G_sub.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines')

    node_x = []
    node_y = []
    for node in G_sub.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            showscale=True,
            colorscale='YlGnBu',
            size=10,
            color=communities,
            line_width=2))

    fig = go.Figure(data=[edge_trace, node_trace],
                 layout=go.Layout(
                    title='Interactive Social Network Visualization',
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=5,t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                )
    
    fig.write_html('processed/interactive_graph.html')
    print("Interactive visualization saved to processed/interactive_graph.html")

if __name__ == "__main__":
    visualize()
