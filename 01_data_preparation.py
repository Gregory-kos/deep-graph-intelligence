import os
import torch
from torch_geometric.datasets import Planetoid
import networkx as nx
import pandas as pd

def prepare_data():
    print("Loading PubMed dataset (Large Social/Citation Network)...")
    # Load the PubMed dataset
    dataset = Planetoid(root='./data', name='PubMed')
    data = dataset[0]

    # Convert to NetworkX for classical analysis
    print("Converting to NetworkX graph...")
    edge_index = data.edge_index.numpy()
    G = nx.Graph()
    G.add_edges_from(edge_index.T)
    
    print(f"Graph loaded with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    
    # Save the torch data object for the GNN part
    if not os.path.exists('processed'):
        os.makedirs('processed')
    torch.save(data, 'processed/graph_data.pt')
    
    print("Data preparation complete. Saved to processed/graph_data.pt")

if __name__ == "__main__":
    prepare_data()
