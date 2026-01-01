[![CraigDoesData][logo]][link]

[logo]: https://www.craigdoesdata.com/img/logo/logo.png
[link]: https://www.craigdoesdata.com/

# Personal Research Librarian (PRL)

A command-line application that serves as a personal research librarian. Ingest PDFs, notes, and documents, build a local vector index, and query your personal knowledge base using natural language with grounded answers and citations.

## Features

- **Document Ingestion**: Parse PDFs, Markdown, HTML, and plain text files
- **Local Vector Storage**: All embeddings stored locally using LanceDB
- **Semantic Search**: Find relevant content using AI embeddings
- **Natural Language Queries**: Ask questions about your documents
- **Grounded Answers**: Get answers with citations to source documents
- **Privacy-First**: All processing happens locally; only query synthesis uses external API - you can change this to use a local model if desired

Codex, Claude Code or similar tools will help you make changes to configure or change the functionality to meet your needs.

## Retrieval-Augmented Generation (RAG)

PRL uses a local vector RAG pipeline. Documents are chunked, embedded with sentence-transformers, and stored in a LanceDB vector database. At query time the question is embedded, LanceDB runs cosine similarity search with MMR diversity filtering to pick top-k chunks, and those chunks are fed to the LLM (Gemini) to synthesize a cited answer.

This approach is efficient because embeddings are computed once and reused, vector search happens locally in LanceDB, and only a small, relevant context window is sent to the LLM. It is a strong fit for a personal research library because it keeps answers grounded in your documents, scales to large collections, and preserves local-first privacy.

## Architecture

```
Documents → Ingestion → Chunking → Embedding → Vector Store
                                                    ↓
User Query → Query Embedding → Similarity Search → Top-K Chunks
                                                    ↓
                              Retrieved Context → LLM Synthesis → Answer + Citations
```

### Components

- **Ingestion**: PDF (PyMuPDF), Markdown (frontmatter), HTML (BeautifulSoup), Text
- **Chunking**: Semantic splitting with overlap (500 tokens default, 50 token overlap)
- **Embedding**: sentence-transformers (all-MiniLM-L6-v2, 384 dimensions)
- **Vector Store**: LanceDB (embedded, no server required)
- **Retrieval**: Similarity search with MMR diversity filtering
- **Synthesis**: Google Gemini 3 Flash for answer generation

## Installation

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the package
pip install -e .
```

## Configuration

Set your Google API key for LLM synthesis:

```bash
export GOOGLE_API_KEY=your_api_key_here
```

Here is an example of my working configuration:

![Successful Configuration](prl_successful_config.png)

You may wish to set yours up in this way.

## Usage

### Index Documents

```bash
# Index a single file
prl index document.pdf

# Index a directory
prl index ~/Documents/research/

# Index recursively
prl index ~/Documents/research/ --recursive

# Force re-index
prl index document.pdf --force
```

### Query Your Documents

```bash
# Ask a question
prl query "What papers have I read about attention mechanisms?"

# Show source chunks
prl query "Summarize my notes on transformers" --show-sources

# Output as JSON
prl query "What are the key findings?" --json
```

### Interactive Chat

```bash
prl chat
```

### Other Commands

```bash
# View index status
prl status
prl status --detailed

# Search without LLM
prl search "neural networks"

# Remove documents
prl remove document.pdf
prl remove --all  # Clear entire index

# View configuration
prl config --show

# List available LLM models
prl models
```

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run linting
ruff check src/

# Type checking
mypy src/
```

## License

MIT
