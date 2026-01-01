"""CLI interface for Personal Research Librarian."""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import typer
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.markdown import Markdown

from prl import __version__
from prl.config import get_config, load_config, save_config, get_config_path
from prl.ingestion import get_parser
from prl.chunking import TextSplitter
from prl.embedding import EmbeddingService
from prl.storage import VectorStore
from prl.retrieval import Retriever
from prl.synthesis import LLMSynthesizer
from prl.models.schemas import DocumentMetadata

app = typer.Typer(
    name="prl",
    help="Personal Research Librarian - Query your document collection",
    add_completion=False,
)
console = Console()


def json_response(
    command: str,
    data: Any,
    status: str = "success",
    error: Optional[dict] = None,
    timing_ms: Optional[int] = None,
) -> dict:
    """Create a standardized JSON response envelope."""
    return {
        "status": status,
        "command": command,
        "timestamp": datetime.now().isoformat() + "Z",
        "timing_ms": timing_ms or 0,
        "data": data,
        "error": error,
    }


def output_json(response: dict) -> None:
    """Output JSON response to stdout."""
    print(json.dumps(response, indent=2, default=str))


def version_callback(value: bool):
    if value:
        console.print(f"Personal Research Librarian v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None,
        "--version",
        "-v",
        help="Show version and exit",
        callback=version_callback,
        is_eager=True,
    ),
):
    """Personal Research Librarian - A CLI for querying your personal document collection."""
    config = get_config()
    config.ensure_dirs()


@app.command()
def index(
    path: Path = typer.Argument(..., help="File or directory to index"),
    recursive: bool = typer.Option(
        False, "--recursive", "-r", help="Process subdirectories"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Re-index even if unchanged"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    stream: bool = typer.Option(False, "--stream", help="Stream progress as JSON events"),
):
    """Index a file or directory of documents."""
    start_time = time.time()
    config = get_config()

    if not path.exists():
        if json_output:
            output_json(json_response(
                "index",
                None,
                status="error",
                error={"code": "PATH_NOT_FOUND", "message": f"Path does not exist: {path}", "details": {}}
            ))
            raise typer.Exit(1)
        console.print(f"[red]Error:[/red] Path does not exist: {path}")
        raise typer.Exit(1)

    # Collect files to process
    files_to_process: list[Path] = []
    if path.is_file():
        files_to_process.append(path)
    else:
        pattern = "**/*" if recursive else "*"
        for ext in config.indexing.supported_extensions:
            files_to_process.extend(path.glob(f"{pattern}{ext}"))

    if not files_to_process:
        if json_output:
            output_json(json_response("index", {
                "documents_processed": 0,
                "documents_skipped": 0,
                "chunks_created": 0,
                "processing_details": []
            }, timing_ms=int((time.time() - start_time) * 1000)))
            return
        console.print("[yellow]No supported files found to index.[/yellow]")
        return

    if json_output and stream:
        print(json.dumps({"event": "start", "total_files": len(files_to_process)}))

    if not json_output:
        console.print(f"Found {len(files_to_process)} file(s) to process")

    # Initialize services
    vector_store = VectorStore()
    embedding_service = EmbeddingService()
    splitter = TextSplitter(
        chunk_size=config.indexing.chunk_size,
        chunk_overlap=config.indexing.chunk_overlap,
    )

    indexed = 0
    skipped = 0
    total_chunks = 0
    processing_details: list[dict] = []

    if json_output:
        # Process without rich progress for JSON output
        for i, file_path in enumerate(files_to_process, 1):
            detail = _process_file(
                file_path, vector_store, embedding_service, splitter, force
            )
            processing_details.append(detail)

            if detail["status"] == "indexed":
                indexed += 1
                total_chunks += detail.get("chunks", 0)
            else:
                skipped += 1

            if stream:
                print(json.dumps({
                    "event": "progress",
                    "file": str(file_path),
                    "index": i,
                    "status": detail["status"],
                    "chunks": detail.get("chunks", 0)
                }))

        timing_ms = int((time.time() - start_time) * 1000)

        if stream:
            print(json.dumps({
                "event": "complete",
                "documents_processed": indexed,
                "documents_skipped": skipped,
                "chunks_created": total_chunks
            }))
        else:
            output_json(json_response("index", {
                "documents_processed": indexed,
                "documents_skipped": skipped,
                "chunks_created": total_chunks,
                "processing_details": processing_details
            }, timing_ms=timing_ms))
    else:
        # Use rich progress for terminal output
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Indexing...", total=len(files_to_process))

            for file_path in files_to_process:
                progress.update(task, description=f"Processing: {file_path.name}")
                detail = _process_file(
                    file_path, vector_store, embedding_service, splitter, force
                )
                processing_details.append(detail)

                if detail["status"] == "indexed":
                    indexed += 1
                    total_chunks += detail.get("chunks", 0)
                elif detail["status"] == "error":
                    console.print(f"[red]Error processing {file_path.name}:[/red] {detail.get('reason', 'Unknown error')}")
                else:
                    skipped += 1

                progress.advance(task)

        console.print()
        console.print(f"[green]Indexed:[/green] {indexed} file(s)")
        if skipped:
            console.print(f"[yellow]Skipped:[/yellow] {skipped} file(s) (unchanged)")


def _process_file(
    file_path: Path,
    vector_store: VectorStore,
    embedding_service: EmbeddingService,
    splitter: TextSplitter,
    force: bool,
) -> dict:
    """Process a single file for indexing."""
    try:
        parser = get_parser(str(file_path))
        parsed = parser.parse(file_path)

        # Check if already indexed (by hash)
        if not force:
            existing = vector_store.get_document_by_hash(parsed.hash)
            if existing:
                return {
                    "path": str(file_path),
                    "status": "skipped",
                    "reason": "Already indexed (unchanged)"
                }

        # Remove old version if exists
        existing_by_path = vector_store.get_document_by_path(str(file_path.absolute()))
        if existing_by_path:
            vector_store.remove_document(existing_by_path.id)

        # Create document metadata
        doc_metadata = DocumentMetadata(
            source_path=parsed.source_path,
            filename=parsed.filename,
            file_type=parsed.file_type,
            title=parsed.title,
            created_at=parsed.created_at,
            hash=parsed.hash,
            page_count=parsed.page_count,
            word_count=parsed.word_count,
            tags=parsed.tags,
        )

        # Chunk the document
        chunk_result = splitter.split_document(parsed, doc_metadata.id)

        if not chunk_result.chunks:
            return {
                "path": str(file_path),
                "status": "skipped",
                "reason": "No content extracted"
            }

        # Generate embeddings
        texts = [chunk.text for chunk in chunk_result.chunks]
        embeddings = embedding_service.embed_texts(texts)

        # Store in vector database
        vector_store.add_document(
            metadata=doc_metadata,
            chunks=chunk_result.chunks,
            embeddings=embeddings,
        )

        return {
            "path": str(file_path),
            "status": "indexed",
            "chunks": len(chunk_result.chunks),
            "pages": parsed.page_count
        }

    except Exception as e:
        return {
            "path": str(file_path),
            "status": "error",
            "reason": str(e)
        }


@app.command()
def status(
    detailed: bool = typer.Option(
        False, "--detailed", "-d", help="Show per-document breakdown"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Show index statistics."""
    start_time = time.time()
    vector_store = VectorStore()
    stats = vector_store.get_stats()
    cfg = get_config()

    if json_output:
        documents = []
        if stats["document_count"] > 0:
            for doc in vector_store.get_all_documents():
                documents.append({
                    "id": doc.id,
                    "filename": doc.filename,
                    "title": doc.title,
                    "indexed_at": doc.indexed_at.isoformat() + "Z",
                    "chunks": 0,  # Would need to query chunks table for this
                    "file_type": doc.file_type,
                    "word_count": doc.word_count,
                    "source_path": doc.source_path,
                })

        output_json(json_response("status", {
            "index_path": str(cfg.db_path),
            "total_documents": stats["document_count"],
            "total_chunks": stats["chunk_count"],
            "total_words": stats["total_words"],
            "storage_bytes": 0,  # Would need to calculate from files
            "last_indexed": documents[0]["indexed_at"] if documents else None,
            "embedding_model": cfg.embedding.model,
            "file_types": stats.get("file_types", {}),
            "documents": documents if detailed else []
        }, timing_ms=int((time.time() - start_time) * 1000)))
        return

    console.print(Panel.fit("Index Statistics", style="bold blue"))
    console.print(f"Documents: {stats['document_count']}")
    console.print(f"Chunks: {stats['chunk_count']}")
    console.print(f"Total Words: {stats['total_words']:,}")

    if stats["file_types"]:
        console.print("\nBy File Type:")
        for file_type, count in stats["file_types"].items():
            console.print(f"  {file_type}: {count}")

    if detailed and stats["document_count"] > 0:
        console.print("\n")
        documents = vector_store.get_all_documents()

        table = Table(title="Indexed Documents")
        table.add_column("Title", style="cyan")
        table.add_column("Type")
        table.add_column("Words", justify="right")
        table.add_column("Indexed At")

        for doc in documents:
            table.add_row(
                doc.title[:40] + "..." if len(doc.title) > 40 else doc.title,
                doc.file_type,
                str(doc.word_count),
                doc.indexed_at.strftime("%Y-%m-%d %H:%M"),
            )

        console.print(table)


@app.command()
def remove(
    path_or_id: str = typer.Argument(..., help="Document path or ID to remove"),
    all_docs: bool = typer.Option(False, "--all", help="Clear entire index"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Remove a document from the index."""
    start_time = time.time()
    vector_store = VectorStore()

    if all_docs:
        if json_output:
            # Get all docs first
            all_documents = vector_store.get_all_documents()
            removed = [{"id": doc.id, "filename": doc.filename} for doc in all_documents]
            vector_store.clear()
            output_json(json_response("remove", {
                "removed": removed,
                "not_found": []
            }, timing_ms=int((time.time() - start_time) * 1000)))
            return

        if typer.confirm("Are you sure you want to clear the entire index?"):
            vector_store.clear()
            console.print("[green]Index cleared.[/green]")
        return

    # Try to find by path first
    doc = vector_store.get_document_by_path(path_or_id)
    if not doc:
        doc = vector_store.get_document(path_or_id)

    if not doc:
        if json_output:
            output_json(json_response("remove", {
                "removed": [],
                "not_found": [path_or_id]
            }, timing_ms=int((time.time() - start_time) * 1000)))
            return
        console.print(f"[red]Error:[/red] Document not found: {path_or_id}")
        raise typer.Exit(1)

    vector_store.remove_document(doc.id)

    if json_output:
        output_json(json_response("remove", {
            "removed": [{"id": doc.id, "filename": doc.filename, "title": doc.title}],
            "not_found": []
        }, timing_ms=int((time.time() - start_time) * 1000)))
    else:
        console.print(f"[green]Removed:[/green] {doc.title}")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of sources"),
    show_sources: bool = typer.Option(
        False, "--show-sources", "-s", help="Display retrieved chunks"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Ask a question about your documents."""
    start_time = time.time()
    config = get_config()
    api_key_env = config.llm.google.api_key_env

    if not os.environ.get(api_key_env):
        if json_output:
            output_json(json_response(
                "query",
                None,
                status="error",
                error={
                    "code": "API_KEY_MISSING",
                    "message": f"{api_key_env} environment variable not set",
                    "details": {}
                }
            ))
            raise typer.Exit(1)
        console.print(f"[yellow]Warning:[/yellow] {api_key_env} not set. LLM synthesis will fail.")
        console.print(f"Set it with: export {api_key_env}=your_api_key")

    if json_output:
        # Process without rich progress for JSON output
        retriever = Retriever(final_k=top_k)
        results = retriever.retrieve(question)

        if not results:
            output_json(json_response("query", {
                "answer": "No relevant documents found for this query.",
                "confidence": "low",
                "citations": [],
                "chunks_retrieved": 0,
                "chunks_considered": 0,
                "suggested_followups": []
            }, timing_ms=int((time.time() - start_time) * 1000)))
            return

        synthesizer = LLMSynthesizer()
        response = synthesizer.synthesize(question, results)

        citations = []
        for result in results:
            citations.append({
                "document_id": result.document.id,
                "filename": result.document.filename,
                "title": result.document.title,
                "page": result.chunk.page_number,
                "section": result.chunk.section_title,
                "chunk_id": result.chunk.id,
                "relevance_score": round(result.score, 3),
                "excerpt": result.chunk.text[:100] + "..." if len(result.chunk.text) > 100 else result.chunk.text
            })

        output_json(json_response("query", {
            "answer": response.answer,
            "confidence": response.confidence.lower(),
            "citations": citations,
            "chunks_retrieved": response.chunks_retrieved,
            "chunks_considered": top_k,
            "suggested_followups": []
        }, timing_ms=int((time.time() - start_time) * 1000)))
        return

    # Rich terminal output
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("Searching documents...", total=None)

        retriever = Retriever(final_k=top_k)
        results = retriever.retrieve(question)

        if not results:
            console.print("\n[yellow]No relevant documents found.[/yellow]")
            raise typer.Exit(0)

        progress.update(progress.task_ids[0], description="Generating answer...")

        synthesizer = LLMSynthesizer()
        response = synthesizer.synthesize(question, results)

    console.print()
    console.print(Panel(Markdown(response.answer), title="Answer", border_style="green"))

    console.print(
        f"\n[dim]Sources: {response.sources_used} documents, "
        f"{response.chunks_retrieved} chunks retrieved[/dim]"
    )
    console.print(f"[dim]Confidence: {response.confidence}[/dim]")

    if show_sources:
        console.print("\n[bold]Retrieved Sources:[/bold]")
        for i, result in enumerate(results, 1):
            source_text = result.chunk.text[:200] + "..." if len(result.chunk.text) > 200 else result.chunk.text
            console.print(
                Panel(
                    f"{source_text}\n\n[dim]Score: {result.score:.3f}[/dim]",
                    title=f"[{i}] {result.document.filename}"
                    + (f" (p. {result.chunk.page_number})" if result.chunk.page_number else ""),
                )
            )


@app.command()
def chat():
    """Interactive chat mode."""
    console.print(Panel.fit("Personal Research Librarian v" + __version__, style="bold blue"))
    console.print("Type 'quit' to exit, 'sources' to see last retrieval\n")

    config = get_config()
    api_key_env = config.llm.google.api_key_env
    if not os.environ.get(api_key_env):
        console.print(f"[yellow]Warning:[/yellow] {api_key_env} not set. LLM synthesis will fail.")

    retriever = Retriever()
    synthesizer = LLMSynthesizer()

    messages: list[dict] = []
    last_results: list = []

    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            console.print("Goodbye!")
            break

        if user_input.lower() == "sources":
            if not last_results:
                console.print("[yellow]No sources from last query.[/yellow]")
            else:
                for i, result in enumerate(last_results, 1):
                    section = f" (Section: {result.chunk.section_title})" if result.chunk.section_title else ""
                    console.print(f"[{i}] {result.document.filename}{section}")
                    console.print(f"    \"{result.chunk.text[:100]}...\"")
            continue

        with console.status("Searching..."):
            results = retriever.retrieve(user_input)
            last_results = results

        with console.status("Thinking..."):
            if not messages:
                response = synthesizer.synthesize(user_input, results)
                answer = response.answer
            else:
                messages.append({"role": "user", "content": user_input})
                answer = synthesizer.chat(messages, results)

            messages.append({"role": "user", "content": user_input})
            messages.append({"role": "assistant", "content": answer})

        console.print(f"\n[bold green]PRL:[/bold green] {answer}")


@app.command()
def search(
    terms: str = typer.Argument(..., help="Search terms"),
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum results"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """Full-text search (no LLM)."""
    start_time = time.time()
    retriever = Retriever()
    results = retriever.search_fulltext(terms, limit=limit)

    if json_output:
        search_results = []
        for result in results:
            search_results.append({
                "document_id": result.document.id,
                "filename": result.document.filename,
                "title": result.document.title,
                "chunk_id": result.chunk.id,
                "text": result.chunk.text,
                "page": result.chunk.page_number,
                "section": result.chunk.section_title,
                "score": round(result.score, 3)
            })

        output_json(json_response("search", {
            "query": terms,
            "results": search_results
        }, timing_ms=int((time.time() - start_time) * 1000)))
        return

    if not results:
        console.print("[yellow]No matching documents found.[/yellow]")
        return

    table = Table(title=f"Search Results for '{terms}'")
    table.add_column("Document", style="cyan")
    table.add_column("Section")
    table.add_column("Score", justify="right")
    table.add_column("Preview")

    for result in results:
        preview = result.chunk.text[:60] + "..." if len(result.chunk.text) > 60 else result.chunk.text
        table.add_row(
            result.document.filename,
            result.chunk.section_title or "-",
            f"{result.score:.3f}",
            preview,
        )

    console.print(table)


@app.command()
def models(
    contains: Optional[str] = typer.Option(
        None, "--contains", "-c", help="Filter models by substring"
    ),
    limit: int = typer.Option(
        0, "--limit", "-l", help="Maximum models to display (0 for all)"
    ),
    api_version: Optional[str] = typer.Option(
        None, "--api-version", help="Override API version (v1, v1beta, v1alpha)"
    ),
    vertexai: bool = typer.Option(
        False, "--vertexai", help="Use Vertex AI endpoints (overrides config)"
    ),
    gemini: bool = typer.Option(
        False, "--gemini", help="Force Gemini API endpoints (overrides config)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """List available models for your current API credentials."""
    config = get_config()
    google_cfg = config.llm.google

    use_vertexai = google_cfg.vertexai
    if vertexai:
        use_vertexai = True
    if gemini:
        use_vertexai = False

    api_key_env = google_cfg.api_key_env
    api_key = os.environ.get(api_key_env)
    if not use_vertexai and not api_key:
        if json_output:
            output_json(json_response(
                "models",
                None,
                status="error",
                error={
                    "code": "API_KEY_MISSING",
                    "message": f"{api_key_env} environment variable not set",
                    "details": {}
                }
            ))
            raise typer.Exit(1)
        console.print(f"[red]Error:[/red] {api_key_env} environment variable not set")
        console.print(f"Set it with: export {api_key_env}=your_api_key")
        raise typer.Exit(1)

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        if json_output:
            output_json(json_response(
                "models",
                None,
                status="error",
                error={
                    "code": "DEPENDENCY_MISSING",
                    "message": f"google-genai not available: {exc}",
                    "details": {}
                }
            ))
            raise typer.Exit(1)
        console.print(f"[red]Error:[/red] google-genai not available: {exc}")
        raise typer.Exit(1)

    version = api_version or google_cfg.api_version
    http_options = types.HttpOptions(api_version=version) if version else None

    project = google_cfg.project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = (
        google_cfg.location
        or os.environ.get("GOOGLE_CLOUD_LOCATION")
        or os.environ.get("GOOGLE_CLOUD_REGION")
    )
    if not use_vertexai:
        project = None
        location = None

    try:
        client = genai.Client(
            api_key=api_key,
            vertexai=use_vertexai,
            project=project,
            location=location,
            http_options=http_options,
        )
        model_pager = client.models.list()
    except Exception as exc:
        if json_output:
            output_json(json_response(
                "models",
                None,
                status="error",
                error={
                    "code": "MODEL_LIST_FAILED",
                    "message": str(exc),
                    "details": {
                        "api_version": version,
                        "vertexai": use_vertexai,
                        "project": project,
                        "location": location,
                    },
                }
            ))
            raise typer.Exit(1)
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    filtered: list[dict[str, Any]] = []
    contains_lower = contains.lower() if contains else None

    try:
        for model in model_pager:
            name = model.name or ""
            display = model.display_name or ""
            actions = model.supported_actions or []
            if contains_lower:
                if contains_lower not in name.lower() and contains_lower not in display.lower():
                    continue
            filtered.append({
                "name": name,
                "display_name": display,
                "description": model.description or "",
                "supported_actions": actions,
                "input_token_limit": model.input_token_limit,
                "output_token_limit": model.output_token_limit,
            })
            if limit and len(filtered) >= limit:
                break
    except Exception as exc:
        if json_output:
            output_json(json_response(
                "models",
                None,
                status="error",
                error={
                    "code": "MODEL_LIST_FAILED",
                    "message": str(exc),
                    "details": {
                        "api_version": version,
                        "vertexai": use_vertexai,
                        "project": project,
                        "location": location,
                    },
                }
            ))
            raise typer.Exit(1)
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    if json_output:
        output_json(json_response("models", {
            "api_version": version,
            "vertexai": use_vertexai,
            "count": len(filtered),
            "models": filtered
        }))
        return

    api_label = version or "default"
    title = f"Available Models (api_version={api_label}, vertexai={use_vertexai})"
    table = Table(title=title)
    table.add_column("Name", style="cyan")
    table.add_column("Display")
    table.add_column("Actions")
    table.add_column("In/Out Tokens", justify="right")

    for item in filtered:
        actions = ", ".join(item["supported_actions"]) if item["supported_actions"] else "-"
        token_limits = "-"
        if item["input_token_limit"] or item["output_token_limit"]:
            token_limits = f"{item['input_token_limit'] or '-'} / {item['output_token_limit'] or '-'}"
        table.add_row(
            item["name"] or "-",
            item["display_name"] or "-",
            actions,
            token_limits,
        )

    console.print(table)


@app.command(name="config")
def config_cmd(
    show: bool = typer.Option(False, "--show", help="Show current configuration"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """View or edit configuration."""
    cfg = get_config()

    if json_output:
        output_json(json_response("config", {
            "config_path": str(get_config_path()),
            "data_dir": str(cfg.data_path),
            "db_path": str(cfg.db_path),
            "indexing": {
                "chunk_size": cfg.indexing.chunk_size,
                "chunk_overlap": cfg.indexing.chunk_overlap,
                "supported_extensions": cfg.indexing.supported_extensions
            },
            "embedding": {
                "model": cfg.embedding.model,
                "device": cfg.embedding.device,
                "batch_size": cfg.embedding.batch_size
            },
            "retrieval": {
                "top_k": cfg.retrieval.top_k,
                "final_k": cfg.retrieval.final_k,
                "mmr_lambda": cfg.retrieval.mmr_lambda,
                "min_score": cfg.retrieval.min_score
            },
            "llm": {
                "provider": cfg.llm.provider,
                "model": cfg.llm.model,
                "temperature": cfg.llm.temperature,
                "max_tokens": cfg.llm.max_tokens,
                "google": {
                    "api_key_env": cfg.llm.google.api_key_env,
                    "api_version": cfg.llm.google.api_version,
                    "vertexai": cfg.llm.google.vertexai,
                    "project": cfg.llm.google.project,
                    "location": cfg.llm.google.location,
                },
            }
        }))
        return

    if show:
        console.print(Panel.fit("Current Configuration", style="bold blue"))
        console.print(f"Data directory: {cfg.data_path}")
        console.print(f"Database path: {cfg.db_path}")
        console.print(f"\n[bold]Indexing:[/bold]")
        console.print(f"  Chunk size: {cfg.indexing.chunk_size} tokens")
        console.print(f"  Chunk overlap: {cfg.indexing.chunk_overlap} tokens")
        console.print(f"  Extensions: {', '.join(cfg.indexing.supported_extensions)}")
        console.print(f"\n[bold]Embedding:[/bold]")
        console.print(f"  Model: {cfg.embedding.model}")
        console.print(f"  Device: {cfg.embedding.device}")
        console.print(f"\n[bold]Retrieval:[/bold]")
        console.print(f"  Top-K: {cfg.retrieval.top_k}")
        console.print(f"  Final-K: {cfg.retrieval.final_k}")
        console.print(f"  MMR Lambda: {cfg.retrieval.mmr_lambda}")
        console.print(f"\n[bold]LLM:[/bold]")
        api_version = cfg.llm.google.api_version or "default"
        console.print(f"  Provider: {cfg.llm.provider}")
        console.print(f"  Model: {cfg.llm.model}")
        console.print(f"  Temperature: {cfg.llm.temperature}")
        console.print(f"  Max tokens: {cfg.llm.max_tokens}")
        console.print(f"  API version: {api_version}")
        console.print(f"  Vertex AI: {cfg.llm.google.vertexai}")
        if cfg.llm.google.project:
            console.print(f"  Project: {cfg.llm.google.project}")
        if cfg.llm.google.location:
            console.print(f"  Location: {cfg.llm.google.location}")
        console.print(f"  API key env: {cfg.llm.google.api_key_env}")
    else:
        config_path = get_config_path()
        console.print(f"Configuration file: {config_path}")

        if not config_path.exists():
            if typer.confirm("Config file doesn't exist. Create default config?"):
                save_config(cfg)
                console.print(f"[green]Created:[/green] {config_path}")


if __name__ == "__main__":
    app()
