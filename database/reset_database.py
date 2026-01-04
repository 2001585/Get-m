# database/reset_database.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from database.graph_db import reset_graph_database
from database.vector_db import reset_vector_database

def reset_all_databases():
    """모든 데이터베이스 초기화"""
    print("Resetting graph database...")
    reset_graph_database()
    
    print("Resetting vector database...")
    reset_vector_database()
    
    print("All databases have been reset.")

if __name__ == "__main__":
    reset_all_databases()
