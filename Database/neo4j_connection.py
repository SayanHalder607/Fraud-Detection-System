# database/neo4j_connection.py
from neo4j import GraphDatabase
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

class Neo4jConnection:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def load_transactions(self, csv_path, batch_size=500):
        if not os.path.exists(csv_path):
            print(f"❌ Error: CSV file not found at {csv_path}")
            return
            
        df = pd.read_csv(csv_path)
        # Convert df to list of dicts for Neo4j
        records = df.to_dict('records')
        
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE")
            
            print(f"Seeding {len(records)} transactions into Neo4j using batching...")
            
            # Use UNWIND for high-speed batch loading
            query = """
            UNWIND $batch AS row
            MERGE (f:Account {id: row.from_account})
            MERGE (t:Account {id: row.to_account})
            CREATE (tx:Transaction {
                tx_id: row.transaction_id,
                amount: row.amount,
                timestamp: toString(row.timestamp),
                is_fraud: row.is_fraud
            })
            CREATE (f)-[:SENT]->(tx)
            CREATE (tx)-[:RECEIVED]->(t)
            """
            
            for i in range(0, len(records), batch_size):
                batch = records[i:i+batch_size]
                session.run(query, batch=batch)
                print(f"  Processed {min(i + batch_size, len(records))}/{len(records)}...")
                
        print("Graph loaded successfully!")

    def create_transaction(self, from_account, to_account, amount):
        """Create a simple TRANSFERRED relationship between accounts"""
        with self.driver.session() as session:
            result = session.run(
                """
                MERGE (a:Account {id: $from_acc})
                MERGE (b:Account {id: $to_acc})
                CREATE (a)-[:TRANSFERRED {amount: $amt}]->(b)
                RETURN a.id, b.id, $amt AS amount
                """,
                from_acc=from_account, to_acc=to_account, amt=amount
            )
            return result.single()
    
    def find_incoming_transfers(self, account_id):
        """Find all accounts that sent money to the given account"""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a:Account)-[t:TRANSFERRED]->(b:Account {id: $acc_id})
                RETURN a.id AS from_account, t.amount AS amount
                """,
                acc_id=account_id
            )
            return [{"from_account": record["from_account"], "amount": record["amount"]} for record in result]

# Example usage
if __name__ == "__main__":
    # Get credentials from environment
    URI = os.getenv("NEO4J_URI")
    USER = os.getenv("NEO4J_USER")
    PASSWORD = os.getenv("NEO4J_PASSWORD")

    if not all([URI, USER, PASSWORD]):
        print("❌ Error: Missing Neo4j credentials in environment variables.")
    else:
        conn = Neo4jConnection(URI, USER, PASSWORD)

        # Clear existing data for a fresh start (Optional, but good for demo)
        # with conn.driver.session() as s: 
        #    s.run("MATCH (n) DETACH DELETE n")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(base_dir, 'data', 'transactions.csv')
        
        conn.load_transactions(csv_path)
        conn.close()
        print("Done.")
