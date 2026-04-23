import json
import os
from typing import List, Tuple, Any
import tempfile
import shutil

import faiss
import numpy as np


def _read_faiss_index(path: str) -> faiss.IndexFlatL2:
    # Fallback для Windows и Unicode-путей: читаем через временный ASCII-путь.
    if os.name == "nt":
        temp_path = os.path.join(tempfile.gettempdir(), "pcef9_faiss_index_read.bin")
        shutil.copyfile(path, temp_path)
        return faiss.read_index(temp_path)
    return faiss.read_index(path)


def load_index(index_path: str, meta_path: str) -> Tuple[faiss.IndexFlatL2, np.ndarray]:
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise RuntimeError(
            "FAISS index or metadata not found. "
            "Run `python backend/build_index.py` first to build the RAG index."
        )

    index = _read_faiss_index(index_path)
    metadata = np.load(meta_path, allow_pickle=True)
    return index, metadata


def search_similar(
    index: faiss.IndexFlatL2,
    metadata: np.ndarray,
    query_vec: np.ndarray,
    k: int = 3,
) -> List[Any]:
    distances, indices = index.search(query_vec, k)
    idxs = indices[0]
    results = []
    for i in idxs:
        if 0 <= i < len(metadata):
            results.append(metadata[i])
    return results


def load_faq_data(path: str):
    """Загружает FAQ данные из JSON файла."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


