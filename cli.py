import os
import sys
import click
import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

# Add workspace path to system path to ensure clean imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from document_loader import get_supported_files, load_file
from vector_store import (
    get_indexed_files,
    add_file_to_index,
    delete_file_from_index,
    clear_index,
    get_db_stats
)
from rag_engine import generate_rag_stream

console = Console()


def check_lm_studio_server() -> bool:
    """Check if the LM Studio server is running on the local port."""
    try:
        response = requests.get(f"{config.LM_STUDIO_BASE_URL}/models", timeout=3)
        return response.status_code == 200
    except requests.RequestException:
        return False


@click.group()
def cli():
    """📚 Local Books RAG System using LM Studio and ChromaDB."""
    pass


@click.command(name="status")
def status_cmd():
    """Show RAG system status and vector database statistics."""
    console.print("\n[bold green]🔍 Checking RAG System Status...[/bold green]\n")
    
    # 1. Connection check
    server_online = check_lm_studio_server()
    if server_online:
        console.print("  LM Studio Server:  [bold green]ONLINE[/bold green] (http://127.0.0.1:1234)")
        try:
            r = requests.get(f"{config.LM_STUDIO_BASE_URL}/models")
            models = [m["id"] for m in r.json().get("data", [])]
            console.print(f"  Loaded Models:     [cyan]{', '.join(models)}[/cyan]")
        except Exception:
            console.print("  Loaded Models:     [red]Could not retrieve models list[/red]")
    else:
        console.print("  LM Studio Server:  [bold red]OFFLINE[/bold red] (http://127.0.0.1:1234)")
        console.print("                     [yellow]Please make sure LM Studio is running and local server is enabled.[/yellow]")

    # 2. Database statistics
    stats = get_db_stats()
    console.print("\n  [bold]Vector Database (Chroma):[/bold]")
    console.print(f"    Path:            [yellow]{config.CHROMA_DB_DIR}[/yellow]")
    console.print(f"    Total Files:     [bold cyan]{stats['total_files']}[/bold cyan]")
    console.print(f"    Total Chunks:    [bold cyan]{stats['total_chunks']}[/bold cyan]")
    
    if stats['files']:
        console.print("\n  [bold]Indexed Files List:[/bold]")
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("ID", style="dim", width=4)
        table.add_column("File Name", style="cyan")
        table.add_column("Full Path", style="dim")
        
        for idx, f in enumerate(stats['files']):
            table.add_row(str(idx + 1), os.path.basename(f), f)
        console.print(table)
    else:
        console.print("\n  [yellow]No files are indexed yet. Run `python cli.py index` to index your books.[/yellow]")
    console.print()


@click.command(name="index")
def index_cmd():
    """Scan Books folder and index new or modified files."""
    console.print("\n[bold green]🔄 Scanning books for indexing...[/bold green]")
    console.print(f"Target folder: [yellow]{config.BOOKS_DIR}[/yellow]\n")
    
    if not check_lm_studio_server():
        console.print("[bold red]Connection Error:[/bold red] LM Studio is offline.")
        console.print("[yellow]Please start LM Studio and enable the local server because embeddings must be calculated during indexing.[/yellow]\n")
        return

    # 1. Scan files on disk
    with console.status("[bold blue]Scanning files on disk..."):
        all_files = get_supported_files(config.BOOKS_DIR)
        
    if not all_files:
        console.print(f"[yellow]No supported files (.pdf, .md, .txt) found in {config.BOOKS_DIR}[/yellow]\n")
        return
        
    console.print(f"Found [bold cyan]{len(all_files)}[/bold cyan] supported files on disk.")

    # 2. Query index database
    with console.status("[bold blue]Checking existing database entries..."):
        indexed_files = get_indexed_files()

    to_delete = []
    to_index = []

    # 3. Identify files to delete (removed from disk)
    for file_path in indexed_files:
        if not os.path.exists(file_path):
            to_delete.append(file_path)

    # 4. Identify files to index (new or updated)
    for file_path in all_files:
        if file_path not in indexed_files:
            to_index.append(file_path)
        else:
            mtime = os.path.getmtime(file_path)
            # If disk modified time is newer than indexing time, re-index
            if mtime > indexed_files[file_path]:
                to_index.append(file_path)
                to_delete.append(file_path)

    # 5. Clean up removed/outdated files
    if to_delete:
        console.print(f"Cleaning up [bold red]{len(to_delete)}[/bold red] deleted/outdated file entries...")
        for file_path in to_delete:
            delete_file_from_index(file_path)

    # 6. Index new/outdated files
    if not to_index:
        console.print("[bold green]✅ Everything is up to date! Index is synced with Books directory.[/bold green]\n")
        return

    console.print(f"Indexing [bold yellow]{len(to_index)}[/bold yellow] file(s)...")
    
    total_chunks = 0
    total_chars = 0
    failed_files = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console
    ) as progress:
        task = progress.add_task("[cyan]Indexing documents...", total=len(to_index))
        
        for file_path in to_index:
            basename = os.path.basename(file_path)
            progress.update(task, description=f"[cyan]Reading {basename}...")
            
            # Load file
            docs = load_file(file_path)
            if not docs:
                failed_files.append(basename)
                progress.advance(task)
                continue
                
            progress.update(task, description=f"[cyan]Calculating embeddings for {basename}...")
            
            try:
                chunks, chars = add_file_to_index(file_path, docs)
                total_chunks += chunks
                total_chars += chars
            except Exception as e:
                console.print(f"\n[red]Failed to index {basename}: {e}[/red]")
                failed_files.append(basename)
                
            progress.advance(task)
            
    if failed_files:
        console.print(f"\n[yellow]Indexed completed with some failures: {', '.join(failed_files)}[/yellow]")
    else:
        console.print(f"\n[bold green]✅ Indexing completed successfully![/bold green]")
        
    console.print(f"  Processed files:   [bold cyan]{len(to_index) - len(failed_files)}[/bold cyan]")
    console.print(f"  Created chunks:    [bold cyan]{total_chunks}[/bold cyan]")
    console.print(f"  Total characters:  [bold cyan]{total_chars}[/bold cyan]\n")


@click.command(name="query")
@click.argument("question")
@click.option("--model", default=None, help="Specific LLM model to query")
@click.option("--k", default=5, help="Number of context documents to retrieve")
def query_cmd(question, model, k):
    """Query your books with a single question."""
    if not check_lm_studio_server():
        console.print("[bold red]Connection Error:[/bold red] LM Studio server is offline.")
        console.print("[yellow]Please start LM Studio and enable the local server at http://127.0.0.1:1234.[/yellow]\n")
        return

    # Auto-detect loaded model
    selected_model = model
    if not selected_model:
        try:
            r = requests.get(f"{config.LM_STUDIO_BASE_URL}/models")
            models = [m["id"] for m in r.json().get("data", [])]
            if config.DEEPSEEK_LLM_MODEL in models:
                selected_model = config.DEEPSEEK_LLM_MODEL
            elif config.DEFAULT_LLM_MODEL in models:
                selected_model = config.DEFAULT_LLM_MODEL
            elif models:
                selected_model = models[0]
        except Exception:
            pass
            
    if not selected_model:
        selected_model = config.DEFAULT_LLM_MODEL

    console.print(f"[dim]Retrieving source chunks and querying [cyan]{selected_model}[/cyan]...[/dim]\n")

    stream = generate_rag_stream(query=question, model_name=selected_model, k=k)
    first_token = True
    in_thinking = False

    for item in stream:
        if item["type"] == "source_documents":
            docs = item["docs"]
            if docs:
                table = Table(title="📖 Referenced Sources", show_header=True, header_style="bold magenta", box=None)
                table.add_column("Ref", style="dim", width=4)
                table.add_column("Book / Document File", style="cyan")
                table.add_column("Page Location", style="yellow")
                
                for idx, doc in enumerate(docs):
                    fn = doc.metadata.get("filename", "Unknown File")
                    page = f"Page {doc.metadata['page']}" if "page" in doc.metadata else "Text block"
                    table.add_row(f"[{idx+1}]", fn, page)
                console.print(table)
                console.print()
        elif item["type"] == "thinking_start":
            console.print("[bold yellow]🤔 Thinking Process:[/bold yellow]")
            in_thinking = True
        elif item["type"] == "thinking":
            # Print thinking token in dim yellow
            console.print(f"[dim yellow]{item['text']}[/dim yellow]", end="", highlight=False)
        elif item["type"] == "thinking_end":
            console.print("\n")
            in_thinking = False
        elif item["type"] == "content":
            if first_token:
                console.print("[bold green]💬 Answer:[/bold green]")
                first_token = False
            console.print(item["text"], end="", markup=False, highlight=False)
        elif item["type"] == "error":
            console.print(f"\n[bold red]Error:[/bold red] {item['message']}")

    console.print()


@click.command(name="chat")
@click.option("--model", default=None, help="Specific LLM model to query")
@click.option("--k", default=5, help="Number of context documents to retrieve")
def chat_cmd(model, k):
    """Start an interactive chat session with book-focused context."""
    if not check_lm_studio_server():
        console.print("[bold red]Connection Error:[/bold red] LM Studio server is offline.")
        console.print("[yellow]Please start LM Studio and enable the local server at http://127.0.0.1:1234.[/yellow]\n")
        return

    # Auto-detect loaded model
    selected_model = model
    if not selected_model:
        try:
            r = requests.get(f"{config.LM_STUDIO_BASE_URL}/models")
            models = [m["id"] for m in r.json().get("data", [])]
            if config.DEEPSEEK_LLM_MODEL in models:
                selected_model = config.DEEPSEEK_LLM_MODEL
            elif config.DEFAULT_LLM_MODEL in models:
                selected_model = config.DEFAULT_LLM_MODEL
            elif models:
                selected_model = models[0]
        except Exception:
            pass
            
    if not selected_model:
        selected_model = config.DEFAULT_LLM_MODEL

    console.print(Panel(
        f"Model: [bold cyan]{selected_model}[/bold cyan]\n"
        f"Retrieval Context Depth: [yellow]k={k}[/yellow]\n\n"
        "Commands:\n"
        "  [bold cyan]/clear[/bold cyan] - Reset conversation history\n"
        "  [bold cyan]/exit[/bold cyan]  - Close session (or type 'exit')",
        title="📚 Local Books RAG - Interactive Chat",
        style="green"
    ))

    chat_history = []

    while True:
        try:
            query = click.prompt(click.style("You", fg="blue", bold=True))
            query = query.strip()
            
            if not query:
                continue
                
            if query.lower() in ("exit", "quit", "/exit", "/quit"):
                console.print("[yellow]Exiting chat session. Goodbye![/yellow]")
                break
                
            if query.lower() == "/clear":
                chat_history = []
                console.print("[bold green]Conversation history cleared.[/bold green]")
                continue
                
            stream = generate_rag_stream(
                query=query,
                chat_history=chat_history,
                model_name=selected_model,
                k=k
            )
            
            sources = []
            full_response = ""
            in_thinking = False
            first_token = True
            
            for item in stream:
                if item["type"] == "source_documents":
                    sources = item["docs"]
                    if sources:
                        # Summarize sources list
                        source_names = sorted(list(set(os.path.basename(doc.metadata["source"]) for doc in sources)))
                        console.print(f"[dim]🔍 Reference books: {', '.join(source_names)}[/dim]")
                elif item["type"] == "thinking_start":
                    console.print("[dim yellow]thinking...[/dim yellow]")
                    in_thinking = True
                elif item["type"] == "thinking":
                    console.print(f"[dim yellow]{item['text']}[/dim yellow]", end="", highlight=False)
                elif item["type"] == "thinking_end":
                    console.print()
                    in_thinking = False
                elif item["type"] == "content":
                    if first_token:
                        console.print(click.style("Assistant", fg="green", bold=True) + ": ", end="")
                        first_token = False
                    console.print(item["text"], end="", markup=False, highlight=False)
                    full_response += item["text"]
                elif item["type"] == "error":
                    console.print(f"\n[bold red]Error:[/bold red] {item['message']}")
            
            console.print()
            
            if full_response:
                chat_history.append({"role": "user", "content": query})
                chat_history.append({"role": "assistant", "content": full_response})
                
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Exiting chat session. Goodbye![/yellow]")
            break


@click.command(name="clear")
def clear_cmd():
    """Clear all documents and chunks from the RAG index."""
    if click.confirm(click.style("⚠️  Are you sure you want to clear the entire RAG database index?", fg="red", bold=True), abort=True):
        with console.status("[bold red]Clearing database index..."):
            success = clear_index()
        if success:
            console.print("[bold green]✅ Vector store database cleared successfully![/bold green]\n")
        else:
            console.print("[bold red]Failed to clear database vector store.[/bold red]\n")


# Register commands to the main CLI group
cli.add_command(status_cmd)
cli.add_command(index_cmd)
cli.add_command(query_cmd)
cli.add_command(chat_cmd)
cli.add_command(clear_cmd)

if __name__ == "__main__":
    cli()
