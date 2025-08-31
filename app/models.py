from enum import Enum
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class ChunkingStrategy(str, Enum):
    SIMPLE = "simple"
    SENTENCE = "sentence"
    ADAPTIVE_SEMANTIC = "adaptive_semantic"

class IngestRequest(BaseModel):
    client_id: str
    meeting_id: str
    transcript: str
    meeting_timestamp: Optional[datetime] = None
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.SIMPLE
    similarity_threshold: float = 0.8  # For adaptive semantic chunking (0.0-1.0)

class SearchRequest(BaseModel):
    query: str

class Chunk(BaseModel):
    text: str
    embedding: list[float]
    chunk_index: int