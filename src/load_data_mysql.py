import pandas as pd
from sqlalchemy import create_engine

# MySQL connection
engine = create_engine(
    "mysql+pymysql://churn_user:churnpass@localhost/churn_db"
)

# Read CSV
df = pd.read_csv("data/raw/telco_churn.csv")

# Load into MySQL
df.to_sql(
    "churn_raw",
    engine,
    if_exists="replace",
    index=False
)

print("Data loaded successfully:", df.shape)

