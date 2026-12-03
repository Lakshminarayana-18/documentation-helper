import asyncio
import os
import ssl
import re
from typing import Any,Dict,List

from dotenv import load_dotenv
import requests
import certifi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_voyageai import VoyageAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl,TavilyExtract,TavilyMap
from logger import Colors,log_info,log_error,log_header,log_success,log_warning

load_dotenv()

LLMS_TEXT = "https://docs.langchain.com/llms.txt"

#Configure SSL context to use certifi Certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


embeddings = VoyageAIEmbeddings(
    model = "voyage-4", batch_size = 5
)

vectorstore = PineconeVectorStore(index_name="langchain-docs", embedding= embeddings)

tavily_extract = TavilyExtract()
tavily_crawl = TavilyCrawl()
tavily_map = TavilyMap(max_depth=5, max_breadth = 20, max_pages=1000)

# 2. Replace the ENTIRE index_documents_async function (remove asyncio.gather)
async def index_documents_async(documents: List[Document], batch_size: int = 5):
    """Process documents one batch per minute to stay under 3 RPM / 10K TPM."""
    log_header("VECTOR STORAGE PHASE")
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]
    log_info(f"📦 Split into {len(batches)} batches of up to {batch_size} documents")

    successful = 0
    for i, batch in enumerate(batches, start=1):
        try:
            await asyncio.to_thread(vectorstore.add_documents, batch)
            log_success(f"Added batch {i}/{len(batches)} ({len(batch)} documents)")
            successful += 1
        except Exception as e:
            log_error(f"Failed to add batch {i} - {e}")

        if i < len(batches):
            log_info("⏳ Waiting 62 seconds for Voyage AI rate limit to reset...")
            await asyncio.sleep(62)

    if successful == len(batches):
        log_success(f"All batches processed successfully! ({successful}/{len(batches)})")
    else:
        log_warning(f"Processed {successful}/{len(batches)} batches successfully")


async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "🔍 TavilyCrawl: Starting to crawl documentation from https://python.langchain.com/",
        Colors.PURPLE,
    )

    tavily_crawl_results = tavily_crawl.invoke(
        input={
            "url": "https://python.langchain.com/",
            "extract_depth": "advanced",
            "instructions": "Documentatin relevant to ai agents",
            "max_depth": 3,
        }
    )
    if tavily_crawl_results.get("error"):
        log_error(f"TavilyCrawl: {tavily_crawl_results['error']}")
        return
    else:
        log_success(
            f"TavilyCrawl: Successfully crawled {len(tavily_crawl_results)} URLs from documentation site"
        )

    all_docs = []
    for tavily_crawl_result_item in tavily_crawl_results["results"]:
        log_info(
            f"TavilyCrawl: Successfully crawled {tavily_crawl_result_item['url']} from documentation site"
        )
        all_docs.append(
            Document(
                page_content=tavily_crawl_result_item["raw_content"],
                metadata={"source": tavily_crawl_result_item["url"]},
            )
        )

      # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)

    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    await index_documents_async(splitted_docs,batch_size=5)

if __name__ == "__main__":
    asyncio.run(main())

