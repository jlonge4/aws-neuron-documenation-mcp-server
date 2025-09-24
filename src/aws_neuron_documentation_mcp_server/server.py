#!/usr/bin/env python3
"""
AWS Neuron Documentation MCP Server using FastMCP and ChromaDB

This server provides tools to search and retrieve AWS Neuron documentation
using a local ChromaDB vector database for fast semantic search.
"""

import logging
import os
import shutil
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
import requests
from bs4 import BeautifulSoup
from fastmcp import FastMCP

from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from haystack_integrations.components.retrievers.chroma import ChromaQueryTextRetriever
from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner
from haystack.components.preprocessors import DocumentSplitter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aws-neuron-docs-mcp")

# AWS Neuron Documentation base URL
NEURON_DOCS_BASE_URL = "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/"

# Initialize FastMCP
mcp = FastMCP("AWS Neuron Documentation")

# HTTP client for making requests
http_client = httpx.AsyncClient(
    timeout=30.0,
    follow_redirects=True,
    headers={"User-Agent": "AWS-Neuron-Documentation-MCP-Server/0.1.0"},
)

# ChromaDB setup
DB_PATH = Path.home() / ".aws_neuron_docs_mcp" / "chroma_db"
COLLECTION_NAME = "neuron_docs"
document_store = None


async def initialize_db():
    """Initialize ChromaDB and embedding model."""
    global document_store

    try:
        # Create database directory
        DB_PATH.mkdir(parents=True, exist_ok=True)

        document_store = ChromaDocumentStore(
            persist_path=DB_PATH,
            metadata={"name": "AWS Neuron Docs"},
            collection_name=COLLECTION_NAME,
        )
        return document_store

    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


def download_neuron_pdf():
    """Download AWS Neuron documentation PDF"""

    pdf_url = "https://awsdocs-neuron.readthedocs-hosted.com/_/downloads/en/latest/pdf/"

    # Create downloads directory in the same location as the database
    downloads_dir = Path.home() / ".aws_neuron_docs_mcp" / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = downloads_dir / "aws_neuron_docs.pdf"

    print(f"🔄 Downloading PDF from: {pdf_url}")

    try:
        # Use a proper user agent to avoid blocking
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

        response = requests.get(pdf_url, headers=headers, timeout=30)
        response.raise_for_status()

        # Save the PDF
        with open(pdf_path, "wb") as f:
            f.write(response.content)

        print(f"✅ PDF downloaded successfully: {pdf_path}")
        print(f"📊 File size: {len(response.content) / 1024 / 1024:.1f} MB")

        return str(pdf_path)

    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to download PDF: {e}")
        return None


async def process_pdf_with_haystack(pdf_path):
    """Process PDF using Haystack pipeline"""

    if not document_store:
        await initialize_db()

    if not pdf_path or not os.path.exists(pdf_path):
        print("❌ PDF file not found")
        return None

    print(f"🔄 Processing PDF with Haystack: {pdf_path}")

    # Create pipeline
    pipeline = Pipeline()
    pipeline.add_component("converter", PyPDFToDocument())
    pipeline.add_component(
        "cleaner",
        DocumentCleaner(
            remove_empty_lines=True,
            remove_extra_whitespaces=True,
            remove_repeated_substrings=True,
        ),
    )
    pipeline.add_component(
        "splitter",
        DocumentSplitter(split_by="sentence", split_length=5, split_overlap=1),
    )
    pipeline.add_component("writer", DocumentWriter(document_store=document_store))

    # Connect components
    pipeline.connect("converter", "cleaner")
    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "writer")

    # Run pipeline
    try:
        result = pipeline.run({"converter": {"sources": [pdf_path]}})

        docs_written = result.get("writer", {}).get("documents_written", 0)
        print(f"✅ Successfully processed PDF: {docs_written} documents created")

        # Show some stats
        all_docs = document_store.count_documents()
        print(f"📚 Total documents in store: {all_docs}")

        return document_store, result

    except Exception as e:
        print(f"❌ Failed to process PDF: {e}")
        return None, None


async def index_documentation():
    """Download and index AWS Neuron documentation."""

    logger.info("Starting documentation download and indexing...")

    # Download the PDF
    pdf_path = download_neuron_pdf()
    if not pdf_path:
        logger.error("Failed to download documentation PDF.")
        return False

    # Process the PDF with Haystack
    document_store_result, result = await process_pdf_with_haystack(pdf_path)
    if document_store_result:
        logger.info("Documentation indexed successfully.")
        return True
    else:
        logger.error("Failed to index documentation.")
        return False


@mcp.tool()
async def index_neuron_docs() -> str:
    """Index AWS Neuron documentation for the first time.

    Returns:
        Status message about the indexing process
    """
    global document_store
    try:
        if not document_store:
            await initialize_db()

        # Check if already indexed
        count = document_store.count_documents()
        if count > 0:
            return f"Documentation already indexed ({count} documents). Use 'reindex_neuron_docs' to refresh."

        # Index the documentation
        success = await index_documentation()

        if success and document_store:
            final_count = document_store.count_documents()
            return (
                f"Successfully indexed {final_count} AWS Neuron documentation chunks."
            )
        else:
            return "Error during indexing process."

    except Exception as e:
        logger.error(f"Indexing error: {e}")
        return f"Error indexing documentation: {e}"


@mcp.tool()
async def reindex_neuron_docs() -> str:
    """Re-index AWS Neuron documentation, replacing existing data.

    Returns:
        Status message about the re-indexing process
    """
    global document_store
    try:
        logger.info("Starting re-indexing process...")

        # Remove the existing database directory if it exists
        if DB_PATH.exists():
            logger.info(f"Removing existing database at {DB_PATH}")
            shutil.rmtree(DB_PATH)

        # Reset the global document store
        document_store = None

        # Re-initialize the database
        document_store = await initialize_db()

        # Re-index the documentation
        success = await index_documentation()

        if success and document_store:
            final_count = document_store.count_documents()
            return f"Successfully re-indexed {final_count} AWS Neuron documentation chunks."
        else:
            return "Error during re-indexing process."

    except Exception as e:
        logger.error(f"Re-indexing error: {e}")
        return f"Error re-indexing documentation: {e}"


@mcp.tool()
async def search_neuron_docs(query: str, max_results: int = 5) -> dict:
    """Search AWS Neuron documentation for specific topics, APIs, or concepts using semantic search.

    Args:
        query: Search query for AWS Neuron documentation
        max_results: Maximum number of results to return (default: 5)

    Returns:
        Formatted search results with titles, URLs, and snippets
    """
    try:
        if not document_store:
            await initialize_db()

        # Check if database is populated
        count = document_store.count_documents()
        if count == 0:
            return "Documentation not indexed yet. Please run 'reindex_neuron_docs' first to build the local database."

        # Create retriever and search
        retriever = ChromaQueryTextRetriever(
            document_store=document_store, top_k=max_results
        )
        results = retriever.run(query=query)

        if not results or not results.get("documents"):
            return f"No results found for query: {query}"

        documents = results["documents"]

        return {
            "query": query,
            "results": [
                {
                    "title": doc.meta.get("title", "AWS Neuron Documentation"),
                    "url": doc.meta.get("url", "N/A"),
                    "snippet": doc.content,
                }
                for doc in documents
            ],
        }
    except Exception as e:
        logger.error(f"Search error: {e}")
        return f"Error searching documentation: {e}"


@mcp.tool()
async def get_neuron_doc_content(url: str) -> str:
    """Retrieve the full content of a specific AWS Neuron documentation page from local database or web.

    Args:
        url: URL of the AWS Neuron documentation page to retrieve

    Returns:
        Full text content of the documentation page
    """
    try:
        if not document_store:
            await initialize_db()

        # First try to search in local database for documents matching the URL
        try:
            retriever = ChromaQueryTextRetriever(document_store=document_store, top_k=5)
            results = retriever.run(query=url)

            if results and results.get("documents"):
                # Look for exact URL match
                for doc in results["documents"]:
                    if doc.meta.get("url") == url:
                        title = doc.meta.get("title", "AWS Neuron Documentation")
                        return f"# {title}\n\nSource: {url}\n\n{doc.content}"

                # If no exact match, return the best match
                best_doc = results["documents"][0]
                title = best_doc.meta.get("title", "AWS Neuron Documentation")
                return f"# {title}\n\nSource: {url}\n\n{best_doc.content}"
        except Exception:
            pass  # Fall back to web retrieval

        # Fallback to web retrieval if not in database
        parsed_url = urlparse(url)
        if not parsed_url.netloc and not url.startswith(NEURON_DOCS_BASE_URL):
            url = urljoin(NEURON_DOCS_BASE_URL, url)

        response = await http_client.get(url)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Extract main content
        main_content = (
            soup.find("div", class_="document")
            or soup.find("main")
            or soup.find("article")
        )
        if not main_content:
            main_content = soup.find("body")

        if main_content:
            # Remove navigation, sidebar, and footer elements
            for elem in main_content.find_all(
                ["nav", "aside", "footer", "script", "style"]
            ):
                elem.decompose()

            # Get title
            title = soup.find("h1")
            title_text = (
                title.get_text(strip=True) if title else "AWS Neuron Documentation"
            )

            # Get clean text content
            content = main_content.get_text(separator="\n", strip=True)

            # Clean up excessive whitespace
            lines = [line.strip() for line in content.split("\n") if line.strip()]
            clean_content = "\n".join(lines)

            return f"# {title_text}\n\nSource: {url}\n\n{clean_content}"
        else:
            return f"Could not extract content from {url}"

    except Exception as e:
        logger.error(f"Error retrieving content from {url}: {e}")
        return f"Error retrieving content: {e}"


@mcp.tool()
async def get_db_stats() -> str:
    """Get statistics about the local documentation database.

    Returns:
        Database statistics including document count and sections
    """
    try:
        if not document_store:
            await initialize_db()

        count = document_store.count_documents()
        if count == 0:
            return "Database is empty. Run 'reindex_neuron_docs' to populate it."

        # Get basic statistics
        result = ["Database Statistics:\n"]
        result.append(f"Total documents: {count}")
        result.append(f"Database location: {DB_PATH}")
        result.append(f"Collection name: {COLLECTION_NAME}")

        # Note: Haystack's ChromaDocumentStore doesn't provide easy access to all documents
        # to analyze sections without running a query, so we'll keep it simple for now

        return "\n".join(result)

    except Exception as e:
        logger.error(f"Error getting database stats: {e}")
        return f"Error getting database statistics: {e}"


if __name__ == "__main__":
    mcp.run()
