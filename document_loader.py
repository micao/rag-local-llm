import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SafeTextLoader:
    """A robust loader for plain text and markdown files that tries multiple encodings."""
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Document]:
        encodings = ['utf-8', 'gbk', 'gb18030', 'latin-1', 'utf-16']
        content = None
        used_encoding = None

        for encoding in encodings:
            try:
                with open(self.file_path, 'r', encoding=encoding) as f:
                    content = f.read()
                used_encoding = encoding
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if content is None:
            # Fallback: read with ignore errors
            try:
                with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                used_encoding = 'utf-8 (ignored errors)'
            except Exception as e:
                logger.error(f"Failed to read file {self.file_path}: {e}")
                return []

        # Get file stats
        mtime = os.path.getmtime(self.file_path)
        metadata = {
            "source": os.path.abspath(self.file_path),
            "filename": os.path.basename(self.file_path),
            "encoding": used_encoding,
            "last_modified": mtime
        }
        return [Document(page_content=content, metadata=metadata)]


def get_supported_files(directory: str) -> List[str]:
    """Recursively scan directory and find all supported text, markdown, and pdf files."""
    supported_extensions = ('.txt', '.md', '.pdf')
    file_paths = []
    if not os.path.isdir(directory):
        logger.warning(f"Directory not found: {directory}")
        return []

    for root, _, files in os.walk(directory):
        for file in files:
            # Skip hidden files
            if file.startswith('.'):
                continue
            if file.lower().endswith(supported_extensions):
                file_paths.append(os.path.join(root, file))
    return sorted(file_paths)


def load_file(file_path: str) -> List[Document]:
    """Load a single file depending on its extension and return a list of Documents."""
    abs_path = os.path.abspath(file_path)
    if not os.path.exists(abs_path):
        logger.error(f"File not found: {abs_path}")
        return []

    ext = os.path.splitext(abs_path.lower())[1]
    mtime = os.path.getmtime(abs_path)

    try:
        if ext == '.pdf':
            # Use PyPDFLoader to extract PDF contents
            loader = PyPDFLoader(abs_path)
            docs = loader.load()
            # Inject extra metadata for incremental indexing tracking
            for doc in docs:
                doc.metadata["source"] = abs_path
                doc.metadata["filename"] = os.path.basename(abs_path)
                doc.metadata["last_modified"] = mtime
            return docs
        elif ext in ('.txt', '.md'):
            # Use our custom robust loader
            loader = SafeTextLoader(abs_path)
            return loader.load()
        else:
            logger.warning(f"Unsupported file extension: {ext} for {abs_path}")
            return []
    except Exception as e:
        logger.error(f"Error loading file {abs_path}: {e}")
        return []
