"""OCR service with image OCR and GPT-first PDF text extraction paths."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from typing import Any, Dict, List

import httpx
from openai import AsyncOpenAI
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

from backend.config import get_settings

settings = get_settings()


class OCRService:
    """OCR abstraction for serverless-friendly document extraction."""

    def __init__(self):
        self.typhoon_api_key = settings.TYPHOON_API_KEY
        self.typhoon_endpoint = settings.TYPHOON_OCR_ENDPOINT
        self.typhoon_model = settings.TYPHOON_OCR_MODEL
        self.openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None

    def _has_typhoon(self) -> bool:
        return bool(self.typhoon_api_key and not self.typhoon_api_key.startswith("your-"))

    async def extract_from_image(self, image_bytes: bytes, mime_type: str = "image/png") -> Dict[str, Any]:
        if self._has_typhoon():
            return await self._extract_via_typhoon(
                file_bytes=image_bytes,
                mime_type=mime_type,
                instruction="Extract all text and tables from this document image. Return as JSON.",
                system_prompt=(
                    "You are a document OCR specialist. Extract ALL text and tables from the image. "
                    'Return JSON with "text_blocks" and "tables". Preserve Thai text exactly.'
                ),
                max_tokens=4096,
            )

        if self.openai_client:
            return await self._extract_image_via_openai(image_bytes, mime_type)

        raise RuntimeError("No OCR provider configured. Set TYPHOON_API_KEY or OPENAI_API_KEY.")

    async def extract_from_pdf(self, pdf_bytes: bytes) -> Dict[str, Any]:
        page_texts = self._extract_pdf_pages(pdf_bytes)
        if any(page.strip() for page in page_texts):
            if self.openai_client:
                return await self._structure_pdf_text_with_gpt(page_texts)
            return {"text_blocks": [page for page in page_texts if page.strip()], "tables": []}

        raise RuntimeError(
            "Could not extract text from PDF. "
            "For scanned/image PDFs, configure Typhoon OCR or upload page images instead."
        )

    async def _extract_via_typhoon(
        self,
        *,
        file_bytes: bytes,
        mime_type: str,
        instruction: str,
        system_prompt: str,
        max_tokens: int,
    ) -> Dict[str, Any]:
        b64_file = base64.b64encode(file_bytes).decode("utf-8")
        payload = {
            "model": self.typhoon_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64_file}"},
                        },
                        {"type": "text", "text": instruction},
                    ],
                },
            ],
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }

        headers = {
            "Authorization": f"Bearer {self.typhoon_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(self.typhoon_endpoint, json=payload, headers=headers)
            response.raise_for_status()

        result = response.json()
        content = result["choices"][0]["message"]["content"]
        return self._parse_ocr_response(content)

    async def _extract_image_via_openai(self, image_bytes: bytes, mime_type: str) -> Dict[str, Any]:
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        response = await self.openai_client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an OCR assistant. Extract all visible text and any tables from the image. "
                        'Return valid JSON with keys "text_blocks" and "tables". '
                        'Each table must contain "headers" and "rows".'
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64_image}"},
                        },
                        {"type": "text", "text": "Return OCR output as JSON only."},
                    ],
                },
            ],
            temperature=0.1,
            max_tokens=3000,
        )
        content = response.choices[0].message.content or ""
        return self._parse_ocr_response(content)

    def _extract_pdf_pages(self, pdf_bytes: bytes) -> List[str]:
        if PdfReader is None:
            return []
        reader = PdfReader(BytesIO(pdf_bytes))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return [part.strip() for part in pages if part.strip()]

    async def _structure_pdf_text_with_gpt(self, page_texts: List[str]) -> Dict[str, Any]:
        batches: List[str] = []
        current_batch = ""

        for index, page_text in enumerate(page_texts, start=1):
            page_block = f"[PAGE {index}]\n{page_text}\n"
            if current_batch and len(current_batch) + len(page_block) > 12000:
                batches.append(current_batch)
                current_batch = page_block
            else:
                current_batch += page_block

        if current_batch:
            batches.append(current_batch)

        text_blocks: List[str] = []
        summaries: List[str] = []

        for batch in batches:
            response = await self.openai_client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You receive raw text extracted from a PDF. "
                            "Clean obvious layout noise, preserve the original language, "
                            "group the content into logical text blocks, and provide a short summary. "
                            'Return valid JSON with keys "text_blocks" (list of strings) and "summary" (string).'
                        ),
                    },
                    {
                        "role": "user",
                        "content": batch,
                    },
                ],
                temperature=0.1,
                max_tokens=2500,
            )

            parsed = self._parse_ocr_response(response.choices[0].message.content or "")
            blocks = parsed.get("text_blocks", [])
            if isinstance(blocks, list):
                text_blocks.extend([block for block in blocks if isinstance(block, str) and block.strip()])

            summary = parsed.get("summary")
            if isinstance(summary, str) and summary.strip():
                summaries.append(summary.strip())

        result = {
            "text_blocks": text_blocks or page_texts,
            "tables": [],
        }
        if summaries:
            result["summary"] = "\n".join(summaries)
        return result

    def _parse_ocr_response(self, content: str) -> Dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        if "```json" in content:
            json_str = content.split("```json", 1)[1].split("```", 1)[0].strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

        if "```" in content:
            json_str = content.split("```", 1)[1].split("```", 1)[0].strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass

        return {
            "text_blocks": [content],
            "tables": [],
        }


ocr_service = OCRService()
