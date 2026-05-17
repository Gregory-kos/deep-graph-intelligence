import torch
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np

def add_node_to_graph(data, feature_vector, connections):
    """
    Dynamically adds a new node and its edges to the existing PyTorch Geometric Data object.
    
    Args:
        data: The original Data object.
        feature_vector: A torch tensor of features for the new node.
        connections: A list of node indices the new node is connected to.
        
    Returns:
        updated_data: A new Data object containing the additional node and edges.
    """
    new_node_id = data.num_nodes
    
    # Add features
    new_x = torch.cat([data.x, feature_vector.view(1, -1)], dim=0)
    
    # Add bidirectional edges
    new_edges = []
    for target_node in connections:
        new_edges.append([new_node_id, target_node])
        new_edges.append([target_node, new_node_id])
    
    new_edge_index = torch.cat([data.edge_index, torch.tensor(new_edges).t().long()], dim=1)
    
    # Create new data object (we copy y to maintain original size, the new node's y is unknown/dummy)
    # y doesn't strictly need to be expanded for inference
    updated_data = Data(x=new_x, edge_index=new_edge_index)
    
    return updated_data, new_node_id

def predict_new_node(model, data, node_id):
    """
    Runs inference for a specific node.
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = F.softmax(out[node_id], dim=0)
        prediction = probs.argmax().item()
    return prediction, probs.cpu().numpy()

def recommend_links(link_predictor, data, node_id, top_k=5):
    """
    Uses the link predictor to suggest potential connections for the new node.
    """
    link_predictor.eval()
    num_nodes = data.num_nodes
    
    # Candidate nodes (all nodes except self and already connected)
    existing_connections = data.edge_index[1, data.edge_index[0] == node_id].tolist()
    candidates = [i for i in range(num_nodes - 1) if i not in existing_connections and i != node_id]
    
    # Pick a random subset of candidates to speed up inference on large graphs
    if len(candidates) > 500:
        candidates = np.random.choice(candidates, 500, replace=False).tolist()
    
    with torch.no_grad():
        z = link_predictor.encode(data.x, data.edge_index)
        
        edge_label_index = torch.tensor([[node_id] * len(candidates), candidates], dtype=torch.long).to(data.x.device)
        scores = link_predictor.decode(z, edge_label_index).sigmoid()
        
        top_indices = scores.argsort(descending=True)[:top_k]
        recommendations = [candidates[i] for i in top_indices]
        rec_scores = scores[top_indices].cpu().numpy()
        
    return recommendations, rec_scores
