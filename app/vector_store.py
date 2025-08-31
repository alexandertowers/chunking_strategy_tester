from models import Chunk
import faiss
import os 
import numpy as np
from typing import List, Dict
import json

class VectorStore:
    def __init__(self):
        self.dimension = 1536
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index_path = "data/faiss_index"
        self.metadata_path = f"{self.index_path}.metadata"
        self.metadata: List[Dict] = []
        
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

    def save_index(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f)

    def add_chunks(self, chunks: List[Chunk]):
        if not chunks:
            return
        
        vecs = np.array([c.embedding for c in chunks], dtype=np.float32)
        if vecs.shape[1] != self.dimension:
            raise ValueError(f"Embedding dim {vecs.shape[1]} != expected {self.dimension}")
        
        faiss.normalize_L2(vecs)
        self.index.add(vecs)

        for c in chunks:
            self.metadata.append({
                "text": c.text,
                "index": c.chunk_index,
                # in future you can add meta ids here (client_id, meeting_id, etc.)
            })

        self.save_index()
        
    def search(self, query_embedding: List[float], top_k: int = 5):
        if self.index.ntotal == 0:
            return [], []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError(f"Query dim {q.shape[1]} != expected {self.dimension}")
        faiss.normalize_L2(q)

        k = min(top_k, max(1, self.index.ntotal))
        D, I = self.index.search(q, k)

        results = []
        for idx, dist in zip(I[0], D[0]):
            if idx == -1:
                continue
            if 0 <= idx < len(self.metadata):
                meta = self.metadata[idx]
                results.append({**meta, "score": float(dist), "faiss_index": int(idx)})

        return D[0].tolist(), results
