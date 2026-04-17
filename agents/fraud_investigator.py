# agents/fraud_investigator.py
import os
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from neo4j import GraphDatabase
import json
from dotenv import load_dotenv

load_dotenv()

class FraudInvestigatorAgent:
    def __init__(self):
        # Initialize Neo4j connection from environment
        neo4j_uri = os.getenv("NEO4J_URI")
        neo4j_user = os.getenv("NEO4J_USER")
        neo4j_password = os.getenv("NEO4J_PASSWORD")
        
        if not all([neo4j_uri, neo4j_user, neo4j_password]):
            raise ValueError("Missing Neo4j credentials in environment variables.")
            
        self.neo4j_driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        
        # Initialize Gemini LLM
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("Missing GOOGLE_API_KEY in environment variables.")
            
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
        
        # Create tools
        self._setup_tools()
        
        # Create agent
        self.agent = create_react_agent(self.llm, self.tools)
    
    def _setup_tools(self):
        """Create tool functions that capture self via closure"""
        driver = self.neo4j_driver
        
        @tool
        def query_transaction_graph(cypher_query: str) -> str:
            """Query Neo4j for transaction patterns. Input: Cypher query string"""
            with driver.session() as session:
                result = session.run(cypher_query)
                records = [dict(record) for record in result]
                return json.dumps(records, default=str)
        
        @tool
        def get_account_history(account_id: str) -> str:
            """Get transaction history for an account. Input: account_id"""
            query = f"""
            MATCH (a:Account {{id: '{account_id}'}})
            OPTIONAL MATCH (a)-[:SENT]->(tx:Transaction)-[:RECEIVED]->(b)
            RETURN a.id as account, 
                   COLLECT({{to: b.id, amount: tx.amount}}) as sent_transactions
            """
            with driver.session() as session:
                result = session.run(query)
                records = [dict(record) for record in result]
                return json.dumps(records, default=str)
        
        @tool
        def detect_circular_patterns() -> str:
            """Detect circular transaction patterns (potential round-tripping)"""
            query = """
            MATCH path = (a1:Account)-[:SENT*2..5]->(a1)
            RETURN [node in nodes(path) | node.id] as cycle_nodes, length(path) as cycle_length
            LIMIT 10
            """
            with driver.session() as session:
                result = session.run(query)
                records = [dict(record) for record in result]
                return json.dumps(records, default=str)
        
        @tool
        def analyze_transaction_path(from_account: str, to_account: str) -> str:
            """Analyze fund flow path between two accounts. Input: from_account and to_account"""
            query = f"""
            MATCH path = shortestPath(
                (a1:Account {{id: '{from_account}'}})-[:SENT*..5]->(a2:Account {{id: '{to_account}'}})
            )
            RETURN [node in nodes(path) | node.id] as path_nodes,
                   [rel in relationships(path) | rel.amount] as amounts
            """
            with driver.session() as session:
                result = session.run(query)
                records = [dict(record) for record in result]
                return json.dumps(records, default=str)
        
        self.tools = [
            query_transaction_graph,
            get_account_history,
            detect_circular_patterns,
            analyze_transaction_path
        ]
    
    def investigate(self, alert_id):
        """Run full investigation on a fraud alert"""
        investigation_prompt = f"""
        Investigate fraud alert {alert_id}. 
        1. Check for circular transaction patterns
        2. Analyze any suspicious account activity
        3. Provide a fraud risk assessment
        4. Generate a report with findings
        """
        
        result = self.agent.invoke({"messages": [("user", investigation_prompt)]})
        # Extract the last AI message content
        return result["messages"][-1].content
    
    def generate_fiu_report(self, investigation_results):
        """Generate FIU-ready report"""
        report_prompt = f"""
        Based on this investigation: {investigation_results}
        
        Generate a professional FIU (Financial Intelligence Unit) report that includes:
        1. Executive Summary
        2. Suspicious Activity Description
        3. Transaction Flow Analysis
        4. Risk Assessment
        5. Recommended Actions
        
        Format as a formal report.
        """
        
        report = self.llm.invoke(report_prompt)
        return report.content

# Example usage
if __name__ == "__main__":
    print("Fraud Investigator Agent loading...")
    try:
        investigator = FraudInvestigatorAgent()
        print("Agent ready! Environment configured correctly.")
        
        # Test tool access if needed
        # result = investigator.investigate('TXN_0001')
        # print(result)
    except Exception as e:
        print(f"FAILED: Agent initialization failed: {e}")
