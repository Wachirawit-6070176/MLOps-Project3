"""
Web scraper service using serverless-friendly HTTP fetches.
No Playwright, no subprocess, and graceful fallback when DB is unavailable.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any, AsyncGenerator, Dict, List
from urllib.parse import quote_plus, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from backend.database import AsyncSessionLocal
from backend.models import Chunk, Document
from backend.routes.documents import _build_chunk_rows, _persist_document_to_fallback
from backend.services.chunker import chunk_document

TMP_DIR = tempfile.gettempdir()
DOWNLOAD_DIR = os.path.join(TMP_DIR, "downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

OUTPUT_DIR = os.path.join(TMP_DIR, "scrape_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,th;q=0.8",
}


def _safe_folder_name(name: str, max_len: int = 40) -> str:
    name = re.sub(r'[\\/*?"<>|:]', "", name or "")
    name = re.sub(r"\s+", "_", name).strip("_")
    return name[:max_len] or "site"


def _extract_text_from_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_links_from_html(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for anchor in soup.find_all("a", href=True):
        absolute = urljoin(base_url, anchor["href"])
        if absolute.startswith("http"):
            links.append(absolute)
    return list(dict.fromkeys(links))


def _extract_images_from_html(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    images = []
    for image in soup.find_all("img", src=True):
        absolute = urljoin(base_url, image["src"])
        if absolute.startswith("http"):
            images.append(absolute)
    return list(dict.fromkeys(images))


def _extract_download_links(links: List[str]) -> List[str]:
    doc_extensions = (".pdf", ".csv", ".xlsx", ".xls", ".doc", ".docx")
    return [link for link in links if urlparse(link).path.lower().endswith(doc_extensions)]


async def _download_assets(client: httpx.AsyncClient, urls: List[str], folder: str, max_files: int) -> List[str]:
    os.makedirs(folder, exist_ok=True)
    downloaded: List[str] = []

    for url in urls[:max_files]:
        filename = _safe_folder_name(os.path.basename(urlparse(url).path), max_len=120)
        if not filename:
            continue
        target_path = os.path.join(folder, filename)

        try:
            response = await client.get(url)
            response.raise_for_status()
            with open(target_path, "wb") as file_obj:
                file_obj.write(response.content)
            downloaded.append(target_path)
        except Exception:
            continue

    return downloaded


async def _search_duckduckgo(keyword: str, max_results: int) -> List[Dict[str, str]]:
    url = "https://html.duckduckgo.com/html/"
    async with httpx.AsyncClient(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        response = await client.post(url, data={"q": keyword})
        response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    results: List[Dict[str, str]] = []
    for result in soup.select(".result"):
        link_tag = result.select_one(".result__title a") or result.select_one("a.result__a")
        if not link_tag:
            continue
        href = link_tag.get("href", "").strip()
        if not href.startswith("http"):
            continue
        title = link_tag.get_text(" ", strip=True)
        results.append({"url": href, "title": title, "provider": "duckduckgo"})
        if len(results) >= max_results:
            break
    return results


async def _search_bing_rss(keyword: str, max_results: int) -> List[Dict[str, str]]:
    url = f"https://www.bing.com/search?format=rss&q={quote_plus(keyword)}"
    async with httpx.AsyncClient(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()

    root = ET.fromstring(response.text)
    results: List[Dict[str, str]] = []
    for item in root.findall("./channel/item"):
        link = item.findtext("link") or ""
        title = item.findtext("title") or link
        if not link.startswith("http"):
            continue
        results.append({"url": link, "title": title, "provider": "bing_rss"})
        if len(results) >= max_results:
            break
    return results


async def fetch_search_results(keyword: str, max_results: int = 3) -> List[Dict[str, str]]:
    providers = (_search_duckduckgo, _search_bing_rss)
    merged: List[Dict[str, str]] = []
    seen = set()

    for provider in providers:
        try:
            results = await provider(keyword, max_results=max_results)
        except Exception:
            results = []

        for result in results:
            url = result["url"]
            if url in seen:
                continue
            seen.add(url)
            merged.append(result)
            if len(merged) >= max_results:
                return merged

    return merged


async def _persist_scraped_page(url: str, page_text: str, chunk_rows: list[dict]) -> Dict[str, Any]:
    filename = _safe_folder_name(urlparse(url).netloc) + ".txt"

    try:
        async with AsyncSessionLocal() as db:
            doc = Document(
                filename=filename,
                doc_type="web_scrape",
                source_url=url,
                raw_text=page_text,
                status="processing",
            )
            db.add(doc)
            await db.flush()

            for row in chunk_rows:
                db.add(
                    Chunk(
                        document_id=doc.id,
                        chunk_index=row["chunk_index"],
                        chunk_text=row["chunk_text"],
                        summary=row.get("summary"),
                        token_count=row.get("token_count"),
                        embedding=row.get("embedding"),
                        metadata_=row.get("metadata"),
                    )
                )

            doc.status = "completed"
            await db.commit()
            await db.refresh(doc)
            return {
                "rag_document_id": doc.id,
                "rag_chunks_created": len(chunk_rows),
                "storage_backend": "database",
            }
    except Exception as exc:
        fallback = _persist_document_to_fallback(
            filename=filename,
            doc_type="web_scrape",
            source_url=url,
            cleaned_text=page_text,
            structured_rows=[],
            chunk_rows=chunk_rows,
        )
        fallback["warning"] = f"Stored scraped page in fallback mode: {exc}"
        return {
            "rag_document_id": fallback["id"],
            "rag_chunks_created": len(chunk_rows),
            "storage_backend": "fallback",
            "warning": fallback["warning"],
        }


async def scrape_url(
    url: str,
    download_pdfs: bool = True,
    download_images: bool = True,
    max_files: int = 20,
    save_folder: str = "",
) -> Dict[str, Any]:
    """Scrape a URL using plain HTTP requests and lightweight parsing."""
    try:
        async with httpx.AsyncClient(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            html = response.text

            page_text = _extract_text_from_html(html)
            links = _extract_links_from_html(html, url)
            image_urls = _extract_images_from_html(html, url)
            file_urls = _extract_download_links(links)

            output_folder = save_folder or os.path.join(OUTPUT_DIR, _safe_folder_name(urlparse(url).netloc))
            files = await _download_assets(client, file_urls, os.path.join(output_folder, "files"), max_files) if download_pdfs else []
            images = await _download_assets(client, image_urls, os.path.join(output_folder, "images"), max_files) if download_images else []
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to fetch URL: {exc}",
            "files": [],
            "images": [],
            "page_text": "",
            "links_found": [],
            "url": url,
        }

    result = {
        "success": True,
        "url": url,
        "page_text": page_text,
        "links_found": links[:50],
        "images": [{"url": img} for img in image_urls[:max_files]],
        "files": files,
        "content_length": len(page_text),
    }

    if page_text:
        try:
            chunk_results = await chunk_document(page_text)
            chunk_rows = _build_chunk_rows(chunk_results)
            persistence = await _persist_scraped_page(url, page_text, chunk_rows)
            result.update(persistence)
        except Exception as exc:
            result["rag_error"] = str(exc)

    return result


async def scrape_by_keyword(
    keyword: str,
    max_sites: int = 3,
    max_files_per_site: int = 10,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Search by keyword, then scrape top N result pages."""
    yield {"status": "searching", "message": f"กำลังค้นหา keyword '{keyword}' ผ่าน web search..."}

    safe_keyword = _safe_folder_name(keyword)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    keyword_folder = os.path.join(OUTPUT_DIR, f"{safe_keyword}_{timestamp}")
    os.makedirs(keyword_folder, exist_ok=True)

    targets = await fetch_search_results(keyword, max_results=max_sites)
    urls = [target["url"] for target in targets]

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
                "results": [
                    {
                        "success": False,
                        "error": "ไม่พบผลลัพธ์จาก search providers ที่ใช้งานได้ใน environment นี้",
                    }
                ],
            },
        }
        return

    yield {"status": "found", "message": f"พบ {len(urls)} เว็บไซต์ กำลังเริ่ม scrape ทีละเว็บ..."}

    all_results: List[Dict[str, Any]] = []
    for index, target in enumerate(targets, start=1):
        url = target["url"]
        domain = _safe_folder_name(urlparse(url).netloc)
        site_folder = os.path.join(keyword_folder, f"{index:02d}_{domain}")

        yield {
            "status": "scraping",
            "message": f"[เว็บ {index}/{len(urls)}] กำลังดึงข้อมูลจาก {domain} ผ่าน {target.get('provider', 'search')} ...",
        }

        result = await scrape_url(url, max_files=max_files_per_site, save_folder=site_folder)
        result["source_url"] = url
        result["search_title"] = target.get("title", "")
        result["search_provider"] = target.get("provider", "")
        result["rank"] = index

        if result.get("rag_document_id"):
            yield {
                "status": "ingesting",
                "message": (
                    f"[เว็บ {index}/{len(urls)}] นำข้อมูล '{domain}' เข้า RAG สำเร็จ "
                    f"({result.get('rag_chunks_created', 0)} chunks, {result.get('storage_backend', 'unknown')})"
                ),
            }

        all_results.append(result)

    total_files = []
    total_images = []
    for result in all_results:
        total_files.extend(result.get("files", []))
        total_images.extend(result.get("images", []))

    yield {
        "status": "done",
        "result": {
            "keyword": keyword,
            "output_folder": keyword_folder,
            "urls_scraped": len(urls),
            "urls": urls,
            "total_files": len(total_files),
            "total_images": len(total_images),
            "files": total_files,
            "results": all_results,
        },
    }
