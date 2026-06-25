import logging
from typing import List, Dict, Generator, Any
from openai import OpenAI
import config
from vector_store import search_index

logger = logging.getLogger(__name__)

# Base system prompt template
SYSTEM_PROMPT_TEMPLATE = (
    "You are a helpful, advanced reading assistant for the user's book collection.\n"
    "Use the following pieces of retrieved context from the user's books to answer the question.\n"
    "If the context is not sufficient, answer based on the context as much as possible, "
    "and then supplement with your own knowledge, clearly stating what is from the books "
    "and what is your general knowledge. Always be polite, clear, and structured.\n\n"
    "Retrieved Context:\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n"
)


def format_context(docs: List[Any]) -> str:
    """Format a list of Document objects into a clean text string for the prompt."""
    if not docs:
        return "No relevant context found in books."
        
    formatted = []
    for i, doc in enumerate(docs):
        filename = doc.metadata.get("filename", "Unknown File")
        page_info = f", Page {doc.metadata['page']}" if "page" in doc.metadata else ""
        content = doc.page_content.strip()
        formatted.append(f"Source [{i+1}]: {filename}{page_info}\n{content}\n")
    return "\n".join(formatted)


def convert_history_openai(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Convert conversational history into dict list format for OpenAI messages endpoint."""
    messages = []
    if not history:
        return messages
    for msg in history:
        messages.append({
            "role": msg.get("role", "user"),
            "content": msg.get("content", "")
        })
    return messages


def generate_rag_stream(
    query: str,
    chat_history: List[Dict[str, str]] = None,
    model_name: str = None,
    k: int = 5,
    temperature: float = 0.7
) -> Generator[Dict[str, Any], None, None]:
    """
    Execute vector search, construct conversational prompt, query the local LLM via OpenAI SDK,
    and yield streaming updates (including sources, thinking steps, and response tokens).
    
    Yields:
        {"type": "source_documents", "docs": List[Document]}
        {"type": "thinking_start"}
        {"type": "thinking", "text": str}
        {"type": "thinking_end"}
        {"type": "content", "text": str}
    """
    # 1. Retrieve relevant documents from the index
    docs = search_index(query, k=k)
    yield {"type": "source_documents", "docs": docs}

    # 2. Build context text and prompt
    context_str = format_context(docs)
    system_instruction = SYSTEM_PROMPT_TEMPLATE.format(context=context_str)

    # 3. Assemble message list: System Instructions + Chat History + Current Query
    messages = [{"role": "system", "content": system_instruction}]
    if chat_history:
        messages.extend(convert_history_openai(chat_history))
    messages.append({"role": "user", "content": query})

    # 4. Stream response from LLM using native OpenAI API client to support reasoning_content
    client = OpenAI(base_url=config.LM_STUDIO_BASE_URL, api_key="lm-studio")
    selected_model = model_name or config.DEFAULT_LLM_MODEL
    
    in_thinking = False
    thinking_started_emitted = False
    
    try:
        response = client.chat.completions.create(
            model=selected_model,
            messages=messages,
            temperature=temperature,
            stream=True
        )
        
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            
            # Check for native reasoning content (DeepSeek-R1 under LM Studio)
            reasoning = getattr(delta, "reasoning_content", None)
            content = getattr(delta, "content", None)
            
            if reasoning:
                if not thinking_started_emitted:
                    yield {"type": "thinking_start"}
                    thinking_started_emitted = True
                    in_thinking = True
                yield {"type": "thinking", "text": reasoning}
            elif content:
                if in_thinking:
                    yield {"type": "thinking_end"}
                    in_thinking = False
                yield {"type": "content", "text": content}
                
        # Final safety cleanup for thinking block state
        if in_thinking:
            yield {"type": "thinking_end"}
            
    except Exception as e:
        logger.error(f"Error streaming response from LLM: {e}")
        yield {"type": "error", "message": str(e)}

