# BigBird RAG — Long-Sequence Document QA System

A retrieval-augmented generation (RAG) pipeline for question answering over long documents. The system uses BigBird to encode documents into vector embeddings, stores them in PostgreSQL with pgvector, and retrieves relevant context at inference time to answer natural language questions.

---

## Architecture

```
User Question
     |
     v
BigBird Encoder (query embedding)
     |
     v
pgvector Similarity Search (HNSW index)
     |
     v
Top-K Relevant Documents
     |
     v
BigBirdForQuestionAnswering (answer extraction)
     |
     v
Answer
```

**Components:**

- `src/db_insert.py` — Loads the QuALITY dataset and inserts documents into PostgreSQL
- `src/embed.py` — Encodes all documents with BigBird and stores embeddings in the database
- `src/retriever.py` — Given a query, embeds it and retrieves the most similar documents via cosine similarity
- `src/qa.py` — Feeds retrieved context and the question into BigBirdForQuestionAnswering to extract an answer
- `src/main.py` — Interactive CLI loop for asking questions

---

## Requirements

- Python 3.10+
- PostgreSQL 16
- pgvector extension
- NVIDIA GPU (recommended — tested on RTX 4060)
- CUDA 12.4

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-username/bigbird-rag.git
cd bigbird-rag
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Install PyTorch with CUDA support**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

**5. Set up PostgreSQL**

Create the database and enable the pgvector extension:

```sql
CREATE DATABASE bigbird_qa;
\c bigbird_qa
CREATE EXTENSION vector;
```

Create the documents table:

```sql
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    title TEXT,
    content TEXT,
    embedding vector(768)
);

CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
```

**6. Configure your database password**

Open each script in `src/` and replace `your_password_here` with your PostgreSQL password. Alternatively, use a `.env` file with a library like `python-dotenv`.

---

## Usage

**Step 1 — Insert documents into the database**

```bash
python src/db_insert.py
```

**Step 2 — Generate and store embeddings**

This step runs BigBird over all documents and saves their vector representations to PostgreSQL. It may take 30-60 minutes depending on your hardware.

```bash
python src/embed.py
```

**Step 3 — Start the QA system**

```bash
python src/main.py
```

Then type any factual question:

```
Question: What is the name of the spaceship in the story?
Answer: Little Probe
From doc 69 (similarity: 0.9364)
```

Type `quit` to exit.

---

## Models

| Component | Model |
|---|---|
| Document embedding | `google/bigbird-roberta-base` |
| Query embedding | `google/bigbird-roberta-base` |
| Question answering | `vasudevgupta/bigbird-roberta-natural-questions` |

Models are downloaded automatically from Hugging Face on first run and cached locally.

---

## Dataset

This project uses the [QuALITY dataset](https://huggingface.co/datasets/emozilla/quality) — a long-document multiple-choice QA benchmark with articles averaging ~5,000 tokens. The dataset is not included in this repository. It will be downloaded automatically when running `db_insert.py`.

---

## Notes

- The QA model is extractive, not generative. It finds answer spans within retrieved documents rather than generating free-form text. Questions that are factual and specific perform best.
- Embeddings are generated with the base model. For higher retrieval quality, re-run `embed.py` after swapping to a larger encoder.
- The HNSW index provides approximate nearest neighbor search. For exact search, replace `hnsw` with `ivfflat` in the index creation query.

---

## License

MIT
