#!/usr/bin/env python3
"""
Simple utility to pre-index AWS Neuron documentation.

Usage:
    python index_docs.py                    # Index if empty
    python index_docs.py --force           # Force re-index
    python index_docs.py --check           # Check status only
"""

import argparse
import os
import shutil
from pathlib import Path

import requests
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

# Database configuration
DB_PATH = Path.home() / ".aws_neuron_docs_mcp" / "chroma_db"
COLLECTION_NAME = "neuron_docs"
DOWNLOADS_DIR = Path.home() / ".aws_neuron_docs_mcp" / "downloads"


def download_pdf():
    """Download AWS Neuron documentation PDF."""
    pdf_url = "https://awsdocs-neuron.readthedocs-hosted.com/_/downloads/en/latest/pdf/"
    
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = DOWNLOADS_DIR / "aws_neuron_docs.pdf"
    
    print(f"📥 Downloading PDF from: {pdf_url}")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    }
    
    response = requests.get(pdf_url, headers=headers, timeout=30)
    response.raise_for_status()
    
    with open(pdf_path, "wb") as f:
        f.write(response.content)
    
    print(f"✅ Downloaded {len(response.content) / 1024 / 1024:.1f} MB")
    return str(pdf_path)


def process_pdf(pdf_path, document_store):
    """Process PDF and index into ChromaDB."""
    print("🔄 Processing PDF...")
    
    # Create pipeline
    pipeline = Pipeline()
    pipeline.add_component("converter", PyPDFToDocument())
    pipeline.add_component("cleaner", DocumentCleaner(
        remove_empty_lines=True,
        remove_extra_whitespaces=True,
        remove_repeated_substrings=True,
    ))
    pipeline.add_component("splitter", DocumentSplitter(
        split_by="sentence", split_length=5, split_overlap=1
    ))
    pipeline.add_component("writer", DocumentWriter(document_store=document_store))
    
    # Connect components
    pipeline.connect("converter", "cleaner")
    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "writer")
    
    # Run pipeline
    result = pipeline.run({"converter": {"sources": [pdf_path]}})
    docs_written = result.get("writer", {}).get("documents_written", 0)
    
    print(f"✅ Processed into {docs_written} chunks")
    return docs_written


def check_status():
    """Check database status."""
    if not DB_PATH.exists():
        print("📭 Database doesn't exist")
        return 0
    
    try:
        document_store = ChromaDocumentStore(
            persist_path=DB_PATH,
            collection_name=COLLECTION_NAME,
        )
        count = document_store.count_documents()
        
        if count > 0:
            print(f"✅ Database has {count} documents")
        else:
            print("📭 Database is empty")
        
        print(f"📍 Location: {DB_PATH}")
        return count
    except Exception as e:
        print(f"❌ Error checking database: {e}")
        return -1


def index_docs(force=False):
    """Index the documentation."""
    print("🚀 AWS Neuron Documentation Indexer")
    print("=" * 40)
    
    # Check existing database
    if DB_PATH.exists() and not force:
        document_store = ChromaDocumentStore(
            persist_path=DB_PATH,
            collection_name=COLLECTION_NAME,
        )
        count = document_store.count_documents()
        if count > 0:
            print(f"📚 Database already has {count} documents")
            print("Use --force to re-index")
            return True
    
    # Clear existing database if force
    if force and DB_PATH.exists():
        print("🗑️  Clearing existing database...")
        shutil.rmtree(DB_PATH)
    
    # Create database
    DB_PATH.mkdir(parents=True, exist_ok=True)
    document_store = ChromaDocumentStore(
        persist_path=DB_PATH,
        metadata={"name": "AWS Neuron Docs"},
        collection_name=COLLECTION_NAME,
    )
    
    try:
        # Download and process
        pdf_path = download_pdf()
        docs_written = process_pdf(pdf_path, document_store)
        
        print(f"\n✅ Success! Indexed {docs_written} documentation chunks")
        print(f"📍 Database: {DB_PATH}")
        print("🎉 MCP server is ready!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="AWS Neuron Documentation Indexer")
    parser.add_argument("--force", action="store_true", 
                       help="Force re-indexing")
    parser.add_argument("--check", action="store_true",
                       help="Check status only")
    
    args = parser.parse_args()
    
    try:
        if args.check:
            check_status()
        else:
            success = index_docs(force=args.force)
            if not success:
                exit(1)
                
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()