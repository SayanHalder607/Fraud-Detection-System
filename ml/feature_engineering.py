# ml/feature_engineering.py
import pandas as pd
import networkx as nx
import os

def build_graph_features(df):
    """Extract graph-based features for each transaction"""
    
    # Build directed graph
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row['from_account'], row['to_account'], 
                   amount=row['amount'], timestamp=row['timestamp'])
    
    # Calculate centrality metrics
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())
    betweenness = nx.betweenness_centrality(G)
    pagerank = nx.pagerank(G)
    
    # Create feature DataFrame
    features = []
    for _, row in df.iterrows():
        features.append({
            'transaction_id': row['transaction_id'],
            'amount': row['amount'],
            'hour_of_day': pd.to_datetime(row['timestamp']).hour,
            'day_of_week': pd.to_datetime(row['timestamp']).dayofweek,
            'from_in_degree': in_degree.get(row['from_account'], 0),
            'from_out_degree': out_degree.get(row['from_account'], 0),
            'from_betweenness': betweenness.get(row['from_account'], 0),
            'from_pagerank': pagerank.get(row['from_account'], 0),
            'to_in_degree': in_degree.get(row['to_account'], 0),
            'to_out_degree': out_degree.get(row['to_account'], 0),
            'to_betweenness': betweenness.get(row['to_account'], 0),
            'to_pagerank': pagerank.get(row['to_account'], 0),
            'is_fraud': row['is_fraud']
        })
    
    return pd.DataFrame(features)

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    df = pd.read_csv(os.path.join(data_dir, 'transactions.csv'))
    features_df = build_graph_features(df)
    features_df.to_csv(os.path.join(data_dir, 'features.csv'), index=False)
    print(f"Features extracted! Shape: {features_df.shape}")
