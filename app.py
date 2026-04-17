# app.py
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import networkx as nx
import numpy as np
from ml.fraud_detector import FraudDetector
from ml.explainable_ai import ExplainableFraudDetector

# Page configuration
st.set_page_config(
    page_title="AI Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS for styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');
    
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0a0f1e 0%, #050a15 100%);
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    .main-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00f0ff 0%, #0057ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }
    
    .metric-label {
        color: #94a3b8;
        font-size: 0.875rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #ffffff;
    }
    
    .fraud-metric {
        color: #ff3366 !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #00f0ff 0%, #0057ff 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 240, 255, 0.4);
    }
    
    /* Custom Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(5, 10, 21, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Load data with caching
@st.cache_data
def load_data():
    try:
        transactions_path = os.path.join(DATA_DIR, 'transactions.csv')
        features_path = os.path.join(DATA_DIR, 'features.csv')
        
        if not os.path.exists(transactions_path) or not os.path.exists(features_path):
            return pd.DataFrame(), pd.DataFrame()
            
        transactions = pd.read_csv(transactions_path)
        features = pd.read_csv(features_path)
        # Parse timestamp
        transactions['timestamp'] = pd.to_datetime(transactions['timestamp'])
        return transactions, features
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame(), pd.DataFrame()

@st.cache_resource
def load_model():
    detector = FraudDetector()
    try:
        detector.load_model()
    except:
        pass
    return detector

@st.cache_resource
def load_explainable_model():
    model = ExplainableFraudDetector()
    try:
        features_df = pd.read_csv(os.path.join(DATA_DIR, 'features.csv'))
        model.train_with_explanations(features_df)
    except Exception as e:
        st.error(f"Error initializing explainable model: {e}")
    return model

# Main App Logic
def main():
    st.markdown('<h1 class="main-title">GraphWatch 🛡️</h1>', unsafe_allow_html=True)
    st.markdown("### AI‑Powered AML & Financial Fraud Detection System")

    # Load data
    transactions, features = load_data()
    
    if transactions.empty:
        st.warning("No transaction data found. Please generate demo data first.")
        if st.button("⚡ Generate Demo Data Now"):
             with st.spinner("Generating synthetic transaction network..."):
                from data.generate_transaction import generate_transactions
                from ml.feature_engineering import build_graph_features
                
                # Generate base transactions
                df_gen = generate_transactions(5000)
                # Build features
                features_gen = build_graph_features(df_gen)
                features_gen.to_csv(os.path.join(DATA_DIR, 'features.csv'), index=False)
                
                st.success("Data generated successfully!")
                st.rerun()
        return

    # Sidebar Filters
    st.sidebar.markdown("## 🔍 Investigation Filters")
    fraud_filter = st.sidebar.multiselect(
        "Detected Pattern Type",
        options=['normal', 'circular', 'layering', 'structuring'],
        default=['circular', 'layering', 'structuring']
    )
    
    min_amt = float(transactions['amount'].min())
    max_amt = float(transactions['amount'].max())
    amount_range = st.sidebar.slider("Transaction Amount Range ($)", min_amt, max_amt, (min_amt, max_amt))

    # Apply filters
    mask = (transactions['fraud_type'].isin(fraud_filter)) & (transactions['amount'].between(amount_range[0], amount_range[1]))
    filtered_df = transactions[mask]

    # Dashboard Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    def metric_card(col, label, value, is_fraud=False):
        css_class = "metric-value fraud-metric" if is_fraud else "metric-value"
        col.markdown(f"""
            <div class="glass-card" style="padding: 15px;">
                <div class="metric-label">{label}</div>
                <div class="{css_class}">{value}</div>
            </div>
        """, unsafe_allow_html=True)

    fraud_count = len(filtered_df[filtered_df['is_fraud'] == 1])
    fraud_pct = (fraud_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
    
    metric_card(col1, "Flows Analyzed", f"{len(filtered_df):,}")
    metric_card(col2, "Suspicious Alerts", f"{fraud_count}", is_fraud=True)
    metric_card(col3, "Risk Exposure", f"${filtered_df['amount'].sum():,.2f}")
    metric_card(col4, "Risk Frequency", f"{fraud_pct:.1f}%", is_fraud=True)

    # Main Visualizations
    col_v1, col_v2 = st.columns([1, 1], gap="medium")

    with col_v1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🚨 Fraud Type Intelligence")
        fraud_dist = filtered_df['fraud_type'].value_counts()
        fig1 = px.pie(
            values=fraud_dist.values, 
            names=fraud_dist.index, 
            hole=0.5,
            color_discrete_sequence=['#00f0ff', '#0057ff', '#ff3366', '#ffcc00']
        )
        fig1.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)', 
            font_color="white", 
            margin=dict(t=30, b=0, l=0, r=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_v2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📈 Alert Velocity")
        filtered_df_copy = filtered_df.copy()
        filtered_df_copy['date'] = filtered_df_copy['timestamp'].dt.date
        daily_fraud = filtered_df_copy.groupby('date')['is_fraud'].sum().reset_index()
        fig2 = px.line(daily_fraud, x='date', y='is_fraud', markers=True)
        fig2.update_traces(line_color='#ff3366', marker=dict(size=8))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)', 
            font_color="white", 
            xaxis_title="Date", 
            yaxis_title="Alerts",
            margin=dict(t=30, b=0, l=0, r=0)
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Graph Visualization Section
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🌐 Network Intelligence Graph")
    st.markdown("_Visualizing high-risk account connections. Blue = Normal, Red = Fraudulent._")
    
    def create_graph_viz(df, max_edges=100):
        # Sample edges for performance
        sample_df = df.head(max_edges)
        
        G = nx.from_pandas_edgelist(sample_df, 'from_account', 'to_account', ['amount', 'is_fraud'])
        pos = nx.spring_layout(G, seed=42, k=0.5)
        
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.7, color='rgba(148, 163, 184, 0.3)'),
            hoverinfo='none',
            mode='lines'
        )

        node_x = []
        node_y = []
        node_text = []
        node_color = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"Account: {node}")
            
            # Check if this node is involved in any fraud in our filtered set
            node_is_fraud = any(sample_df[(sample_df['from_account'] == node) | (sample_df['to_account'] == node)]['is_fraud'] == 1)
            node_color.append('#ff3366' if node_is_fraud else '#00f0ff')

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_text,
            marker=dict(
                showscale=False,
                color=node_color,
                size=14,
                line_width=2,
                line_color='#050a15'
            )
        )

        fig = go.Figure(data=[edge_trace, node_trace],
                     layout=go.Layout(
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=0, l=0, r=0, t=0),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                    )
        return fig

    st.plotly_chart(create_graph_viz(filtered_df), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Detailed Alerts & SHAP Explanations
    st.subheader("📑 Forensic Alert Log")
    alert_df = filtered_df[filtered_df['is_fraud'] == 1].sort_values('timestamp', ascending=False)
    
    if len(alert_df) > 0:
        st.dataframe(
            alert_df[['transaction_id', 'from_account', 'to_account', 'amount', 'fraud_type', 'timestamp']], 
            use_container_width=True
        )
        
        st.markdown("---")
        
        exp_col1, exp_col2 = st.columns([1, 2])
        
        with exp_col1:
            st.markdown("### 🤖 ML Explainability")
            st.markdown("Select a suspicious transaction to understand the AI's reasoning.")
            selected_tx = st.selectbox("Transaction ID", alert_df['transaction_id'].tolist())
            trigger_explain = st.button("🔍 Generate AI Explanation")
        
        if trigger_explain:
            with st.spinner("Calculating SHAP feature importance..."):
                x_model = load_explainable_model()
                feature_row = features[features['transaction_id'] == selected_tx]
                
                if not feature_row.empty:
                    feature_row_ml = feature_row.drop(['transaction_id', 'is_fraud'], axis=1)
                    explanation = x_model.explain_transaction(feature_row_ml)
                    
                    with exp_col2:
                        st.markdown(f"#### Risk Factors for `{selected_tx}`")
                        
                        explain_cols = st.columns(2)
                        for i, (feature, details) in enumerate(explanation.items()):
                            with explain_cols[i % 2]:
                                st.markdown(f"""
                                    <div class="glass-card" style="padding: 12px; border-left: 4px solid {'#ff3366' if details['shap_value'] > 0 else '#00f0ff'}; margin-bottom: 10px;">
                                        <div style="font-size: 0.75rem; color: #94a3b8;">{feature}</div>
                                        <div style="font-size: 1.1rem; font-weight: 600;">{details['value']}</div>
                                        <div style="font-size: 0.8rem; color: {'#ff3366' if details['shap_value'] > 0 else '#00f0ff'};">
                                            {details['impact']}
                                        </div>
                                    </div>
                                """, unsafe_allow_html=True)
                else:
                    st.error("Feature vector not found for this transaction.")
    else:
        st.info("No active threats detected with current filters.")

if __name__ == "__main__":
    main()
