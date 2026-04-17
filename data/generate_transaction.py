# data/generate_transactions.py
import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random
import os


fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

def generate_transactions(num_transactions=10000):
    transactions = []
    accounts = [f'ACC_{i:05d}' for i in range(1, 501)]
    fraud_patterns = ['circular', 'layering', 'structuring', 'normal']
    
    for i in range(num_transactions):
        trans_id = f'TXN_{i:06d}'
        from_acc = random.choice(accounts)
        to_acc = random.choice([a for a in accounts if a != from_acc])
        amount = round(random.uniform(10, 50000), 2)
        timestamp = fake.date_time_between(start_date='-30d', end_date='now')
        
        # Inject fraud patterns (~5% of transactions)
        fraud_type = 'normal'
        if i < num_transactions * 0.05:  # 5% fraudulent
            if i % 3 == 0:
                fraud_type = 'circular'
                amount = round(random.uniform(9000, 11000), 2)  # Near threshold
            elif i % 3 == 1:
                fraud_type = 'layering'
            else:
                fraud_type = 'structuring'
                amount = round(random.uniform(8000, 9999), 2)  # Below reporting threshold
        
        transactions.append({
            'transaction_id': trans_id,
            'from_account': from_acc,
            'to_account': to_acc,
            'amount': amount,
            'timestamp': timestamp,
            'fraud_type': fraud_type,
            'is_fraud': 1 if fraud_type != 'normal' else 0
        })
    
    df = pd.DataFrame(transactions)
    # Save to the same directory as the script
    output_path = os.path.join(os.path.dirname(__file__), 'transactions.csv')
    df.to_csv(output_path, index=False)
    print(f"Generated {num_transactions} transactions successfully.")
    return df

if __name__ == "__main__":
    generate_transactions(10000)
