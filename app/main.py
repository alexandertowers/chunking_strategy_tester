from fastapi import FastAPI
from models import Chunk, IngestRequest, SearchRequest
from embedding_service import EmbeddingService
from vector_store import VectorStore

app = FastAPI()
embedding_service = EmbeddingService()
vector_store = VectorStore()

@app.post("/ingest")
async def ingest(request: IngestRequest):
    chunks = embedding_service.chunk_text(
        request.transcript, 
        strategy=request.chunking_strategy,
        similarity_threshold=request.similarity_threshold
    )
    embeddings = [embedding_service.generate_embedding(chunk) for chunk in chunks]
    chunk_objects = [Chunk(text=chunk, embedding=embedding, chunk_index=i) for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))]
    vector_store.add_chunks(chunk_objects)

    return {"status": "ingested", "chunks": chunks, "embeddings_count": len(embeddings), "chunking_strategy": request.chunking_strategy}

@app.post("/search")
async def search(request: SearchRequest):
    query_embedding = embedding_service.generate_embedding(request.query)
    distances, results = vector_store.search(query_embedding)

    return {"distances": distances, "results": [r["text"] for r in results]}
