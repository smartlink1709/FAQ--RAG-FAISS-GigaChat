import os
from typing import List
import tempfile
import shutil

import faiss
import numpy as np
from dotenv import load_dotenv

from config import EMBEDDING_MODEL
from gigachat_client import create_gigachat_client
from .rag_index import load_faq_data


load_dotenv()
client = create_gigachat_client()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "faqs.json")
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
META_PATH = os.path.join(DATA_DIR, "faqs_metadata.npy")


def _write_faiss_index(index: faiss.IndexFlatL2, target_path: str) -> None:
    # Fallback для Windows и Unicode-путей: запись во временный ASCII-путь и копирование.
    if os.name == "nt":
        temp_path = os.path.join(tempfile.gettempdir(), "pcef9_faiss_index.bin")
        faiss.write_index(index, temp_path)
        shutil.copyfile(temp_path, target_path)
        return
    faiss.write_index(index, target_path)


def embed_texts(texts: List[str]) -> np.ndarray:
    vectors = client.embeddings(texts=texts, model=EMBEDDING_MODEL)
    return np.array(vectors, dtype="float32")


def load_txt_documents(directory: str):
    """
    Загружает все .txt-файлы из папки и приводит их к формату FAQ.
    question — заголовок (первая непустая строка или имя файла),
    answer — остальной текст файла.
    """
    docs = []
    if not os.path.isdir(directory):
        return docs

    for name in os.listdir(directory):
        if not name.lower().endswith(".txt"):
            continue
        path = os.path.join(directory, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
        except OSError:
            continue

        if not content:
            continue

        lines = content.splitlines()
        # первая непустая строка как "заголовок"
        title = next((line.strip() for line in lines if line.strip()), name)
        body_lines = lines[1:] if len(lines) > 1 else []
        body = "\n".join(body_lines).strip() or content

        docs.append(
            {
                "question": title,
                "answer": body,
                "source": name,
            }
        )

    return docs


def main():
    items = []

    # 1) FAQ из JSON (если файл есть)
    if os.path.exists(DATA_PATH):
        faqs = load_faq_data(DATA_PATH)
        items.extend(faqs)
        print(f"Loaded {len(faqs)} FAQ items from faqs.json")

    # 2) Документы из .txt-файлов
    txt_docs = load_txt_documents(DATA_DIR)
    items.extend(txt_docs)
    print(f"Loaded {len(txt_docs)} TXT documents from {DATA_DIR}")

    if not items:
        raise RuntimeError("No data found to build index (no faqs.json and no txt files).")

    texts = [f"{item['question']}\n{item['answer']}" for item in items]

    print(f"Embedding {len(texts)} items...")
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    _write_faiss_index(index, INDEX_PATH)

    # Save metadata (questions + answers + optional source)
    meta = np.array(
        [
            {
                "question": item["question"],
                "answer": item["answer"],
                "source": item.get("source", "faqs.json"),
            }
            for item in items
        ],
        dtype=object,
    )
    np.save(META_PATH, meta)

    print(f"Index built and saved to {INDEX_PATH}")


if __name__ == "__main__":
    main()

