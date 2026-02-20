import psycopg2
import torch
from transformers import BigBirdTokenizer, BigBirdForQuestionAnswering, BigBirdModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load BigBird once
# retriever.py - keep this as base model for embeddings
tokenizer = BigBirdTokenizer.from_pretrained("google/bigbird-roberta-base")
model = BigBirdModel.from_pretrained("google/bigbird-roberta-base").to(device)
model.eval()

conn = psycopg2.connect(
    dbname="bigbird_qa",
    user="postgres",
    password="1234",
    host="localhost",
    port="5432",
)


def embed_query(query):
    inputs = tokenizer(
        query,
        return_tensors="pt",
        max_length=4096,
        truncation=True,
        padding="max_length",
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze().cpu().tolist()


def retrieve(query, top_k=3):
    embedding = embed_query(query)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, title, content,
               1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """,
        (embedding, embedding, top_k),
    )
    results = cur.fetchall()
    cur.close()
    return results


if __name__ == "__main__":
    query = "What is the main topic of the story?"
    results = retrieve(query)
    for doc_id, title, content, similarity in results:
        print(f"\nDoc {doc_id} | Similarity: {similarity:.4f}")
        print(content[:300])
