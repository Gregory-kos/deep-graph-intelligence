import torch
import networkx as nx
import community as community_louvain
import pandas as pd
import os

def run_analysis():
    print("Loading processed data...")
    if not os.path.exists('processed/graph_data.pt'):
        print("Error: Run 01_data_preparation.py first.")
        return

    data = torch.load('processed/graph_data.pt', weights_only=False)
    edge_index = data.edge_index.numpy()
    
    print("Building NetworkX graph...")
    G = nx.Graph()
    G.add_edges_from(edge_index.T)

    # 1. Influencer Identification (Centrality)
    print("Calculating PageRank (Influencer metrics)...")
    pagerank = nx.pagerank(G, alpha=0.85)
    
    print("Calculating Degree Centrality...")
    degree_cent = nx.degree_centrality(G)

    # 2. Community Detection (Echo Chambers)
    print("Detecting communities using Louvain method...")
    partition = community_louvain.best_partition(G)
    
    # Summary of findings
    results = pd.DataFrame({
        'node_id': list(pagerank.keys()),
        'multiplier': list(pagerank.values()),
        'fraction': [degree_cent[node] for node in pagerank.keys()],
        'community': [partition[node] for node in pagerank.keys()]
    })
    
    # Save top influencers
    top_influencers = results.sort_values(by='multiplier', ascending=False).head(10)
    print("\nTop 10 Influencers by Multiplier:")
    print(top_influencers)
    
    # Save results
    results.to_csv('processed/graph_metrics.csv', index=False)
    print(f"\nAnalysis complete. Found {len(set(partition.values()))} communities.")
    print("Results saved to processed/graph_metrics.csv")

if __name__ == "__main__":
    run_analysis()
