import os
import logging
from typing import List, Dict, Set, Tuple
from langchain_core.documents import Document
import requests
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

logger = logging.getLogger(__name__)

class LMStudioEmbeddings(Embeddings):
    """Custom Embeddings class for LM Studio to avoid tiktoken token-id format errors."""
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = requests.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": batch}
                )
                response.raise_for_status()
                data = response.json()
                embeddings.extend([item["embedding"] for item in data["data"]])
            except Exception as e:
                logger.error(f"Error calling LM Studio embeddings API (batch {i//batch_size}): {e}")
                raise e
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        try:
            response = requests.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model, "input": text}
            )
            response.raise_for_status()
            data = response.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            logger.error(f"Error calling LM Studio embedding API for query: {e}")
            raise e


# Global embedding instance cached
_embeddings = None

def get_embeddings() -> Embeddings:
    """Initialize and return the custom embeddings class pointing to LM Studio."""
    global _embeddings
    if _embeddings is None:
        _embeddings = LMStudioEmbeddings(
            base_url=config.LM_STUDIO_BASE_URL,
            model=config.EMBEDDING_MODEL
        )
    return _embeddings


def get_vector_store() -> Chroma:
    """Initialize and return the persistent Chroma vector store."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=config.CHROMA_DB_DIR,
        embedding_function=embeddings,
        collection_name="books_rag"
    )


def get_indexed_files() -> Dict[str, float]:
    """
    Query Chroma for all indexed documents and return a mapping of
    file path -> last modified timestamp.
    """
    db = get_vector_store()
    try:
        # Fetch only metadatas to minimize memory and time
        existing = db.get(include=["metadatas"])
    except Exception as e:
        logger.warning(f"Could not retrieve existing index metadatas: {e}")
        return {}

    indexed_files = {}
    if existing and "metadatas" in existing:
        for meta in existing["metadatas"]:
            if meta and "source" in meta:
                src = meta["source"]
                mtime = meta.get("last_modified", 0.0)
                # Keep the latest modification time seen in the database for this file
                indexed_files[src] = max(indexed_files.get(src, 0.0), float(mtime))
    return indexed_files


def delete_file_from_index(file_path: str, db: Chroma = None) -> int:
    """Delete all chunks associated with a specific file path from the index."""
    if db is None:
        db = get_vector_store()
    
    abs_path = os.path.abspath(file_path)
    try:
        # Get IDs matching the source metadata
        results = db.get(where={"source": abs_path}, include=[])
        ids = results.get("ids", [])
        if ids:
            db.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks for {abs_path} from the vector store.")
            return len(ids)
    except Exception as e:
        logger.error(f"Error deleting {abs_path} from index: {e}")
    return 0


def clear_index() -> bool:
    """Clear all documents from the vector store and clean directory."""
    try:
        db = get_vector_store()
        # Retrieve all IDs in the database and delete them
        all_docs = db.get(include=[])
        ids = all_docs.get("ids", [])
        if ids:
            db.delete(ids=ids)
        
        # If possible, clear files in the persistence directory
        if os.path.exists(config.CHROMA_DB_DIR):
            logger.info("Chroma persistence directory cleared.")
        return True
    except Exception as e:
        logger.error(f"Error clearing index: {e}")
        return False


def get_db_stats() -> Dict[str, any]:
    """Retrieve statistics about the vector store."""
    try:
        db = get_vector_store()
        all_docs = db.get(include=["metadatas"])
        ids = all_docs.get("ids", [])
        metadatas = all_docs.get("metadatas", [])
        
        unique_files = set()
        for meta in metadatas:
            if meta and "source" in meta:
                unique_files.add(meta["source"])
                
        return {
            "total_chunks": len(ids),
            "total_files": len(unique_files),
            "files": sorted(list(unique_files))
        }
    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        return {"total_chunks": 0, "total_files": 0, "files": []}


def add_file_to_index(file_path: str, documents: List[Document], db: Chroma = None) -> Tuple[int, int]:
    """
    Split a file's loaded documents into chunks and add them to the vector store.
    Returns (num_chunks, num_characters).
    """
    if not documents:
        return 0, 0
        
    if db is None:
        db = get_vector_store()
        
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        return 0, 0
        
    # Add to Chroma
    db.add_documents(chunks)
    
    total_chars = sum(len(c.page_content) for c in chunks)
    return len(chunks), total_chars


def search_index(query: str, k: int = 5) -> List[Document]:
    """Search the index for relevant documents matching the query."""
    db = get_vector_store()
    try:
        # Perform similarity search
        return db.similarity_search(query, k=k)
    except Exception as e:
        logger.error(f"Error searching index: {e}")
        return []
