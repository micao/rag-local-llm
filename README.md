# 📚 Local Books RAG System

A local Retrieval-Augmented Generation (RAG) system written in Python that allows you to query and chat with your local book library. Powered by **LM Studio** and **ChromaDB**, all processing and embeddings run 100% locally on your machine.

## ✨ Features

- **Local Embeddings & Generation**: Connects to LM Studio's OpenAI-compatible APIs (`http://127.0.0.1:1234/v1`).
- **Self-Healing Incremental Indexing**:
  - Automatically indexes new books added to the folder.
  - Automatically re-indexes files if their modification times change.
  - Automatically deletes indexed database records if the original file is deleted from disk.
- **DeepSeek-R1 Support**: Built-in parser to isolate and elegantly format reasoning paths (`<think>` blocks).
- **Interactive Chat Session**: Interactive shell keeping conversation history, allowing seamless question-and-answer loops.
- **Premium CLI Interface**: Rich colors, status spinners, progress bars, and metadata display.

---

## 🛠️ Prerequisites

1. **LM Studio**: Make sure you have LM Studio installed and running.
2. **Start the Local Server**:
   - In LM Studio, click the **Local Server** icon (on the left panel).
   - Ensure the server port is set to `1234`.
   - Click **Start Server**.
3. **Load Models**:
   - Load an embedding model (e.g., `text-embedding-nomic-embed-text-v1.5`).
   - Load a chat LLM (e.g., `qwen2.5-coder-14b-instruct-mlx` or `deepseek-r1-distill-qwen-32b-mlx`).

---

## 📂 Configuration

The configurations are defined in `config.py`:
- `BOOKS_DIR`: Set to `/Users/mingfeicao/Books/` by default.
- `CHROMA_DB_DIR`: Persistent folder for Chroma index database (created inside project folder).
- `DEFAULT_LLM_MODEL` / `DEEPSEEK_LLM_MODEL`: Configured model names.

---

## 🚀 Running the System

Ensure you activate the virtual environment first:
```bash
conda activate rag-from-scratch
```

### 1. Check System Status
Show loaded models from LM Studio and index statistics:
```bash
python cli.py status
```

### 2. Scan and Index Books
Index all supported files (`.pdf`, `.md`, `.txt`) in `/Users/mingfeicao/Books/`. This command is incremental:
```bash
python cli.py index
```

### 3. Query the Books (Single Question)
Ask a single question and display source citations:
```bash
python cli.py query "What is the decorator design pattern?"
```

### 4. Interactive Chat Session
Enter an interactive conversational mode:
```bash
python cli.py chat
```
- Type `/clear` inside the chat to reset conversation history.
- Type `/exit` or `exit` to close the chat.

### 5. Clear Database Index
Wipe all indexes from ChromaDB:
```bash
python cli.py clear
```
