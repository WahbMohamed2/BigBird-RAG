import psycopg2
import torch
from transformers import BigBirdTokenizer, BigBirdModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load BigBird
print("Loading BigBird...")
tokenizer = BigBirdTokenizer.from_pretrained("google/bigbird-roberta-base")
model = BigBirdModel.from_pretrained("google/bigbird-roberta-base").to(device)
model.eval()

# Connect to DB
conn = psycopg2.connect(
    dbname="bigbird_qa",
    user="postgres",
    password="1234",
    host="localhost",
    port="5432",
)
cur = conn.cursor()

cur.execute("SELECT id, content FROM documents")
rows = cur.fetchall()

print(f"Embedding {len(rows)} documents...")

for doc_id, content in rows:
    inputs = tokenizer(
        content,
        return_tensors="pt",
        max_length=4096,
        truncation=True,
        padding="max_length",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().tolist()

    cur.execute(
        "UPDATE documents SET embedding = %s WHERE id = %s", (embedding, doc_id)
    )
    conn.commit()
    print(f"  Embedded doc {doc_id}/{len(rows)}")

cur.close()
conn.close()
print("Done!")
