# 🛡️ FraudShield: AI-Powered Fund Flow Fraud Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Neo4j](https://img.shields.io/badge/Database-Neo4j-008CC1.svg)](https://neo4j.com/)

**FraudShield** is a state-of-the-art fraud detection system that combines **Machine Learning**, **Graph Neural Networks (GNN)**, and **Explainable AI (XAI)** to monitor financial transaction flows in real-time. It identifies complex money laundering patterns like Circular Flows, Structuring, and Layering through interactive 3D topological visualizations.

---

## 🚀 Key Features

- **Real-Time Dashboard**: Interactive Streamlit UI with live transaction monitoring and fraud alerts.
- **3D Fund Flow Sphere**: Spatially embedded 3D network graphs for instant pattern recognition of fraud topologies.
- **Explainable AI (XAI)**: SHAP-based feature attribution that explains *why* a specific transaction was flagged.
- **Graph AI Agent**: Autonomous fraud investigation agent powered by **LangGraph** and **Google Gemini** for reasoning over alerts.
- **Multi-Model Detection**: Combines Random Forest classifiers with Graph Neural Networks for enhanced accuracy.

---

## 🛠️ Tech Stack

- **UI/Visualization**: Streamlit, Plotly, NetworkX
- **Machine Learning**: Scikit-Learn, Joblib, SHAP
- **Graph Intelligence**: PyTorch Geometric (GNN), Neo4j
- **AI Agentic Workflow**: LangGraph, Google Gemini Pro
- **Data Handling**: Pandas, NumPy, Faker (Synthetic Generation)

---

## 📁 Project Structure

```text
fraud-detection-system/
├── app.py                    # Main Streamlit dashboard
├── agents/
│   └── fraud_investigator.py # LangGraph AI Agent
├── ml/
│   ├── fraud_detector.py     # Random Forest Classifier
│   ├── explainable_ai.py     # SHAP Explainability module
│   └── gnn_fraud_detector.py # GNN-based detection
├── Database/
│   └── neo4j_connection.py   # Neo4j Integration
├── data/
│   ├── transactions.csv      # Raw Data
│   └── generate_transaction.py # Data Generation Script
├── models/                   # Trained model artifacts
├── requirements.txt          # Python dependencies
└── .env.example              # Environment template
```

---

## 🚦 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/SayanHalder607/Fraud-Detection-System.git
cd fraud-detection-system
```

### 2. Set Up Environment
Create a `.env` file based on `.env.example`:
```bash
cp .env.example .env
# Edit .env with your Neo4j credentials and Google API Key
```

### 3. Install Dependencies
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

---

## 📊 Fraud Topologies Detected

| Type | Description | Color Code |
| :--- | :--- | :--- |
| **Circular** | Funds looping through accounts to disguise origin. | 🔴 Neon Pink |
| **Structuring** | Breaking large sums into small deposits to evade thresholds. | 🟢 Bio Green |
| **Layering** | Complex chains of accounts to obscure the trail. | 🟡 Amber |

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

---

> Built with ❤️ for the future of financial security.
