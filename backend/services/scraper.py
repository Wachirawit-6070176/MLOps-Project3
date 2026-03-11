"""
Web scraper service — lightweight httpx + BeautifulSoup approach.
No Playwright, no subprocess — fully Vercel/serverless compatible.
"""

import os
import re
import time
import asyncio
from typing import List, Dict, Any
from urllib.parse import urlparse, urljoin

import httpx
from bs4 import BeautifulSoup

from backend.database import AsyncSessionLocal
from backend.models import Document, Chunk
from backend.services.chunker import chunk_document


DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "scrape_output")
OUTPUT_DIR = os.path.abspath(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Common headers to mimic a real browser
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,th;q=0.8",
}


def _safe_folder_name(name: str, max_len: int = 40) -> str:
    name = re.sub(r'[\\/*?"<>|:]', '', name or '')
    name = re.sub(r'\s+', '_', name).strip('_')
    return name[:max_len] or "site"


def _extract_text_from_html(html: str) -> str:
    """Extract clean text content from HTML using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove script, style, nav, footer elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    # Get text with newlines between blocks
    text = soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _extract_links_from_html(html: str, base_url: str) -> List[str]:
    """Extract all absolute links from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        absolute = urljoin(base_url, href)
        if absolute.startswith("http"):
            links.append(absolute)
    return list(set(links))


def _extract_images_from_html(html: str, base_url: str) -> List[str]:
    """Extract all image URLs from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    images = []
    for img in soup.find_all("img", src=True):
        src = img["src"]
        absolute = urljoin(base_url, src)
        if absolute.startswith("http"):
            images.append(absolute)
    return list(set(images))


# ============================================================
# Async wrappers for FastAPI
# ============================================================
async def fetch_google_search_results(keyword: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search Google via httpx (simple HTML scraping, no browser needed)."""
    try:
        async with httpx.AsyncClient(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
            url = f"https://www.google.com/search?q={keyword}&num={max_results}"
            response = await client.get(url)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            for g in soup.select("div.g"):
                a_tag = g.select_one("a")
                title_tag = g.select_one("h3")
                if a_tag and title_tag and a_tag.get("href", "").startswith("http"):
                    results.append({
                        "url": a_tag["href"],
                        "title": title_tag.get_text(strip=True),
                    })
                if len(results) >= max_results:
                    break
            return results
    except Exception as e:
        print(f"⚠️ Google search failed: {e}")
        return []


async def scrape_url(
    url: str,
    download_pdfs: bool = True,
    download_images: bool = True,
    max_files: int = 20,
    save_folder: str = "",
) -> Dict[str, Any]:
    """Scrape a URL via httpx + BeautifulSoup (no Playwright needed)."""
    try:
        async with httpx.AsyncClient(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            html = response.text
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to fetch URL: {e}",
            "files": [],
            "images": [],
            "page_text": "",
            "links_found": [],
            "url": url,
        }

    page_text = _extract_text_from_html(html)
    links = _extract_links_from_html(html, url)
    images = _extract_images_from_html(html, url)

    result = {
        "success": True,
        "url": url,
        "page_text": page_text,
        "links_found": links[:50],
        "images": [{"url": img} for img in images[:max_files]],
        "files": [],
    }

    # --- RAG Ingestion Block ---
    if page_text:
        try:
            async with AsyncSessionLocal() as db:
                doc = Document(
                    filename=_safe_folder_name(urlparse(url).netloc) + ".txt",
                    doc_type="web_scrape",
                    source_url=url,
                    raw_text=page_text,
                    status="processing"
                )
                db.add(doc)
                await db.commit()
                await db.refresh(doc)

                chunk_results = await chunk_document(page_text)
                for cr in chunk_results:
                    chunk = Chunk(
                        document_id=doc.id,
                        chunk_index=cr.chunk_index,
                        chunk_text=cr.text,
                        summary=cr.summary,
                        token_count=cr.token_count,
                        embedding=cr.embedding,
                        metadata_={
                            "start_char": cr.start_char,
                            "end_char": cr.end_char,
                        },
                    )
                    db.add(chunk)

                doc.status = "completed"
                await db.commit()

                result["rag_chunks_created"] = len(chunk_results)
                result["rag_document_id"] = doc.id
        except Exception as e:
            print(f"⚠️ Failed to ingest scraped content into RAG: {e}")
            result["rag_error"] = str(e)

    return result


async def scrape_by_keyword(
    keyword: str,
    max_sites: int = 3,
    max_files_per_site: int = 10,
):
    """Search Google for keyword, follow top N links, and scrape them (Async Generator)."""
    yield {"status": "searching", "message": f"🔍 กำลังค้นหา keyword '{keyword}' ใน Google..."}

    safe_kw = _safe_folder_name(keyword)
    ts = time.strftime("%Y%m%d_%H%M%S")
    keyword_folder = os.path.join(OUTPUT_DIR, f"{safe_kw}_{ts}")
    os.makedirs(keyword_folder, exist_ok=True)

    targets = await fetch_google_search_results(keyword, max_results=max_sites)

    all_results = []
    urls = [t["url"] for t in targets]

    if not urls:
        yield {
            "status": "done",
            "result": {
                "keyword": keyword,
                "output_folder": keyword_folder,
                "urls_scraped": 0,
                "urls": [],
                "total_files": 0,
                "total_images": 0,
                "files": [],
                "results": [{"success": False, "error": "ไม่พบผลลัพธ์จาก Google หรือเกิดข้อผิดพลาดในการค้นหา"}],
            }
        }
        return

    yield {"status": "found", "message": f"🌐 พบ {len(urls)} เว็บไซต์ กำลังเริ่มดึงข้อมูลเรียงตามลำดับ..."}

    for idx, target in enumerate(targets, 1):
        url = target["url"]
        domain = _safe_folder_name(urlparse(url).netloc)
        site_folder = os.path.join(keyword_folder, f"{idx:02d}_{domain}")

        yield {"status": "scraping", "message": f"🕷️ [เว็บ {idx}/{len(urls)}] กำลังดึงข้อความจาก {domain} ..."}

        result = await scrape_url(url, max_files=max_files_per_site, save_folder=site_folder)
        result["source_url"] = url
        result["search_title"] = target.get("title", "")
        result["rank"] = idx

        if result.get("rag_document_id"):
            yield {"status": "ingesting", "message": f"🧠 [เว็บ {idx}/{len(urls)}] นำเข้าข้อมูล '{domain}' สู่ระบบ RAG เสร็จสมบูรณ์ (ได้ {result.get('rag_chunks_created')} chunks)"}

        all_results.append(result)

    total_files = []
    total_images = []
    for r in all_results:
        total_files.extend(r.get("files", []))
        total_images.extend(r.get("images", []))

    final_result = {
        "keyword": keyword,
        "output_folder": keyword_folder,
        "urls_scraped": len(urls),
        "urls": urls,
        "total_files": len(total_files),
        "total_images": len(total_images),
        "files": total_files,
        "results": all_results,
    }

    yield {"status": "done", "result": final_result}
