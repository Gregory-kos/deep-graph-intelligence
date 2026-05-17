import streamlit as st
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
import os
import numpy as np
from PIL import Image
import msc_social_graph_analysis.live_inference as live

# --- Model Definitions (Must match training scripts) ---
class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, num_classes, heads=1, concat=False, dropout=0.6)
    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)

class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LinkPredictor, self).__init__()
        self.encoder = GCNEncoder(in_channels, out_channels)
    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)
    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

@st.cache_resource
def load_models_and_data():
    data = torch.load('processed/graph_data.pt', weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    
    gat = GAT(data.num_node_features, num_classes)
    if os.path.exists('processed/gnn_model.pth'):
        gat.load_state_dict(torch.load('processed/gnn_model.pth', weights_only=False))
    
    lp = LinkPredictor(data.num_node_features, 64)
    if os.path.exists('processed/link_predictor.pth'):
        lp.load_state_dict(torch.load('processed/link_predictor.pth', weights_only=False))
        
    return data, gat, lp

# --- Streamlit Setup ---
st.set_page_config(page_title="Social Network AI Dashboard", layout="wide")

st.title("Elite Social Network Analysis Dashboard 🚀")
st.markdown("""
This dashboard presents the results of a top-tier Graph Neural Network project.
We analyzed the **PubMed** dataset (20k nodes) using **Graph Attention Networks (GAT)** and **Ensembles**.
""")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Overview", "Influencer Insights", "AI Performance", "Model Explainability", "Live Social Lab (Simulator)"])

data, gat_model, lp_model = load_models_and_data()

if page == "Project Overview":
    st.header("Graph Structure & Dataset")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Statistics")
        st.write(f"- **Nodes:** {data.num_nodes:,} (Scientific Papers)")
        st.write(f"- **Edges:** {data.num_edges:,} (Citations)")
        st.write(f"- **Features:** {data.num_node_features} (TF-IDF keywords)")
        st.write(f"- **Classes:** {int(data.y.max().item())+1} (Scientific Categories)")
        
    with col2:
        if os.path.exists('processed/subgraph_communities.png'):
            img = Image.open('processed/subgraph_communities.png')
            st.image(img, caption="Network Subgraph (Top Influencers)")

elif page == "Influencer Insights":
    st.header("Network Centrality & Communities")
    if os.path.exists('processed/graph_metrics.csv'):
        df = pd.read_csv('processed/graph_metrics.csv')
        st.subheader("Top 10 Influencers (Multiplier)")
        st.dataframe(df.sort_values(by='multiplier', ascending=False).head(10))
        
        st.subheader("Community & Fraction Distribution")
        comm_counts = df['community'].value_counts().head(10)
        st.bar_chart(comm_counts)
    else:
        st.error("Run 02_network_analysis.py first.")

elif page == "AI Performance":
    st.header("Model Evaluation & Ensembles")
    
    # Ensemble Stats
    if os.path.exists('processed/ensemble_stats.pt'):
        stats = torch.load('processed/ensemble_stats.pt')
        col1, col2, col3 = st.columns(3)
        col1.metric("GCN Accuracy", f"{stats['gcn_acc']:.2%}")
        col2.metric("GAT Accuracy", f"{stats['gat_acc']:.2%}")
        col3.metric("Ensemble Accuracy", f"{stats['ensemble_acc']:.2%}", delta=f"{(stats['ensemble_acc']-stats['gat_acc']):.2%}")
    
    st.divider()
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Confusion Matrix (GAT)")
        if os.path.exists('processed/confusion_matrix.png'):
            st.image('processed/confusion_matrix.png')
            
    with col_b:
        st.subheader("t-SNE Embedding Clusters")
        if os.path.exists('processed/tsne_embeddings.png'):
            st.image('processed/tsne_embeddings.png')

elif page == "Model Explainability":
    st.header("Why did the AI make this prediction?")
    st.markdown("Exploring the decision paths using **GNNExplainer**.")
    
    col_x, col_y = st.columns(2)
    with col_x:
        st.subheader("Local Explanation Subgraph")
        if os.path.exists('processed/node_explanation_gat.png'):
            st.image('processed/node_explanation_gat.png')
            
    with col_y:
        st.subheader("Feature Importance")
        if os.path.exists('processed/feature_importance_gat.png'):
            st.image('processed/feature_importance_gat.png')

elif page == "Live Social Lab (Simulator)":
    st.header("Live Social Network Simulator")
    st.markdown("Simulate adding a new user/paper to the network and see the AI respond in real-time.")
    
    col_input, col_output = st.columns([1, 2])
    
    with col_input:
        st.subheader("Add New Node")
        # For simplicity, we'll pick the mean features or a random existing node's features as template
        template_node = st.number_input("Template Node ID (for features)", 0, data.num_nodes-1, 10)
        
        st.write("Connect this new node to existing influencers:")
        if os.path.exists('processed/graph_metrics.csv'):
            df = pd.read_csv('processed/graph_metrics.csv')
            influencers = df.sort_values(by='pagerank', ascending=False).head(20)['node_id'].tolist()
            selected_friends = st.multiselect("Select connections:", influencers, default=influencers[:3])
        else:
            selected_friends = st.multiselect("Select connections (Node IDs):", [1, 2, 3, 4, 5], default=[1, 2])
            
        if st.button("Register User & Run AI Inference"):
            # Prepare new data
            new_features = data.x[template_node].clone()
            updated_data, new_id = live.add_node_to_graph(data, new_features, selected_friends)
            
            # Predict
            pred, probs = live.predict_new_node(gat_model, updated_data, new_id)
            
            # Recommend
            recs, rec_scores = live.recommend_links(lp_model, updated_data, new_id)
            
            st.session_state['sim_results'] = {
                'pred': pred,
                'probs': probs,
                'recs': recs,
                'rec_scores': rec_scores,
                'new_id': new_id
            }

    with col_output:
        if 'sim_results' in st.session_state:
            res = st.session_state['sim_results']
            st.subheader(f"AI Prediction for New Node {res['new_id']}")
            
            # Show class probabilities
            prob_df = pd.DataFrame({
                'Category': [f"Class {i}" for i in range(len(res['probs']))],
                'Probability': res['probs']
            })
            st.bar_chart(prob_df.set_index('Category'))
            
            st.success(f"The GAT model classifies this new node as: **Class {res['pred']}**")
            
            st.divider()
            st.subheader("AI Recommendations")
            st.write("The Link Predictor suggests connecting with these nodes:")
            rec_df = pd.DataFrame({
                'Node ID': res['recs'],
                'Match Score': res['rec_scores']
            })
            st.table(rec_df)
        else:
            st.info("Configure the new node on the left and click 'Register User' to see AI results.")

st.sidebar.markdown("---")
st.sidebar.info("Developed for MSc Application Portfolio.")
