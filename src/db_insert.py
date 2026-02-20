import psycopg2
from datasets import load_from_disk

# Load dataset
dataset = load_from_disk(r"C:\CODING\BIGBIRD\data\quality")
train_data = dataset["train"]

# Connect to PostgreSQL
conn = psycopg2.connect(
    dbname="bigbird_qa",
    user="postgres",
    password="1234",
    host="localhost",
    port="5432",
)
cur = conn.cursor()

# Insert documents (no embeddings yet, that comes next)
for i, example in enumerate(train_data):
    cur.execute(
        "INSERT INTO documents (title, content) VALUES (%s, %s)",
        (f"doc_{i}", example["article"]),
    )

conn.commit()
cur.close()
conn.close()

print(f"Inserted {len(train_data)} documents.")
