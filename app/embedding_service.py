import tiktoken
import openai
from dotenv import load_dotenv
import numpy as np
from typing import List
import re

from models import ChunkingStrategy

load_dotenv()
class EmbeddingService:
    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.client = openai.OpenAI()
        self.model = "text-embedding-3-small"

    def chunk_text(self, text: str, max_tokens: int = 500, strategy: ChunkingStrategy = ChunkingStrategy.SIMPLE, similarity_threshold: float = 0.8):
        tokens = self.tokenizer.encode(text)
        chunks = []

        if strategy == ChunkingStrategy.SENTENCE:
            sentences = self._split_into_sentences(text)
            for sentence in sentences:
                sentence_tokens = self.tokenizer.encode(sentence)
                for i in range(0, len(sentence_tokens), max_tokens):
                    chunks.append(self.tokenizer.decode(sentence_tokens[i:i + max_tokens]))
        elif strategy == ChunkingStrategy.ADAPTIVE_SEMANTIC:
            chunks = self._adaptive_semantic_chunk(text, max_tokens, similarity_threshold)
        else:
            for i in range(0, len(tokens), max_tokens):
                chunks.append(self.tokenizer.decode(tokens[i:i + max_tokens]))

        return chunks
    
    def _adaptive_semantic_chunk(self, text: str, max_tokens: int, similarity_threshold: float) -> List[str]:

        sentences = self._split_into_sentences(text)
        if not sentences:
            return [text]
            
        sentence_embeddings = []
        for sentence in sentences:
            try:
                embedding = self.generate_embedding(sentence.strip())
                sentence_embeddings.append(embedding)
            except Exception as e:
                print(f"Warning: Failed to generate embedding for sentence, skipping: {e}")
                sentence_embeddings.append(None)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for i, sentence in enumerate(sentences):
            sentence_tokens = len(self.tokenizer.encode(sentence))
            
            if sentence_tokens > max_tokens:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0
                
                tokens = self.tokenizer.encode(sentence)
                for j in range(0, len(tokens), max_tokens):
                    chunk_text = self.tokenizer.decode(tokens[j:j + max_tokens])
                    chunks.append(chunk_text)
                continue
            
            if current_tokens + sentence_tokens > max_tokens:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_tokens = sentence_tokens
                continue
            
            should_group = True
            if (current_chunk and i > 0 and 
                sentence_embeddings[i] is not None and 
                sentence_embeddings[i-1] is not None):
                
                similarity = self._cosine_similarity(
                    sentence_embeddings[i-1], 
                    sentence_embeddings[i]
                )
                should_group = similarity >= similarity_threshold
            
            if should_group:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
            else:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_tokens = sentence_tokens
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks if chunks else [text]
    
    def _split_into_sentences(self, text: str) -> List[str]:
        sentence_endings = r'[.!?]+\s+'
        sentences = re.split(sentence_endings, text)
        
        # Clean up and filter empty sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def _cosine_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            return dot_product / (norm1 * norm2)
        except Exception as e:
            print(f"Warning: Failed to calculate similarity: {e}")
            return 0.0
    
    def generate_embedding(self, text: str):
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            raise
