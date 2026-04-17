# connect_neo4j.py

from neo4j import GraphDatabase

class Neo4jConnection:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def verify_connection(self):
        """Simple query to verify the connection is working"""
        try:
            with self.driver.session() as session:
                result = session.run("RETURN 'Connection successful!' AS message")
                message = result.single()["message"]
                print(message)
                return True
        except Exception as e:
            print(f"Connection failed: {e}")
            return False

# --- Paste your credentials here ---
URI = "neo4j+s://55508319.databases.neo4j.io"  # Your unique URI
USERNAME = "neo4j"                                     # Your username
PASSWORD = "4sCKurOYwlqN2z_6BbmjdfssIoLJzJhnABUcVe8i5zs"  # Your password
# ---------------------------------

# Create a connection instance
conn = Neo4jConnection(URI, USERNAME, PASSWORD)

# Test the connection
if conn.verify_connection():
    print("Successfully connected to Neo4j AuraDB!")
else:
    print("Failed to connect. Please check your credentials and network.")

# Always close the connection when you're done
conn.close()
