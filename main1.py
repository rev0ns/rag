import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer
from pathlib import Path
import os
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from pgvector import Vector
import sys

load_dotenv()


EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

BASE_DIR = Path(__file__).resolve().parent

DATABASE_URL = os.environ["DATABASE_URL"]


tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
model = AutoModel.from_pretrained(EMBEDDING_MODEL).eval()
DIMENSIONS = model.config.hidden_size  


@torch.inference_mode()
def embed(texts: list[str], *, is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []

    prefix = "query: " if is_query else "passage: "
    inputs = tokenizer(
        [prefix + text for text in texts],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    hidden = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

    return normalize(pooled, dim=1).tolist()


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f""" 
            CREATE TABLE IF NOT EXISTS chunks(
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL ,
                embedding vector(768) NOT NULL
            )
        """)
        register_vector(conn)

        vectors = embed(texts = doc_texts,is_query=False)

        for text,vector in zip(doc_texts,vectors):
            conn.execute(""" 
            INSERT INTO chunks (content,embedding)
            VALUES (%s,%s)
            """,(text,Vector(vector)))
def search(question: str,top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(embed([question], is_query=True)[0])

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s:: vector AS distance
            FROM chunks 
            ORDER BY distance
            LIMIT %s
            """, (question_vector,top_k)
        ).fetchall()

def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return 
    while True:
        question = input("Введите вопрос: ")

        for id,content,distance in search(question):
            print(f"ID:{id} | Distance: {distance:.4f}")
            print(content)
            print('--------------')
if __name__ == "__main__":
    main()