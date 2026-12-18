from io import BytesIO
import re

import numpy as np
import pdfplumber
import pymupdf
from pypdf import PdfReader
from rapidocr_onnxruntime import RapidOCR

OCR_ENGINE = RapidOCR()

def extract_pdf_content(
	content: bytes,
) -> tuple[
	list[dict[str, int | str | bool]],
	list[dict[str, int | str | bytes]],
	list[dict[str, int | str | bytes]],
int,
]:
	reader = PdfReader(BytesIO(content))
	pages = []
	images = []
	page_snapshots = []
	table_count = 0
	fitz_document = pymupdf.open(stream=content, filetype="pdf")

	with pdfplumber.open(BytesIO(content)) as plumber_document:
		for page_number, page in enumerate(reader.pages, start=1):
			plumber_page = plumber_document.pages[page_number - 1]
			text = (page.extract_text() or plumber_page.extract_text() or "").strip()
			tables = _format_tables(plumber_page.extract_tables() or [])
			table_count += len(tables)

			pixmap = fitz_document[page_number - 1].get_pixmap(
				matrix=pymupdf.Matrix(1.5, 1.5),
				alpha=False,
			)
			page_image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
				pixmap.height,
				pixmap.width,
				pixmap.n,
			)
			ocr_text = _extract_ocr_text(page_image)
			page_text = _combine_page_content(text, tables, ocr_text)
			pages.append(
				{
					"page": page_number,
					"text": page_text or f"Halaman {page_number}: konten visual tersimpan.",
					"ocr_used": bool(ocr_text),
					"table_count": len(tables),
				}
			)
			page_snapshots.append(
				{"page": page_number, "data": pixmap.tobytes("jpg", jpg_quality=78)}
			)

			try:
				for image_number, image in enumerate(page.images, start=1):
					images.append(
						{
							"page": page_number,
							"index": image_number,
							"name": image.name,
							"data": image.data,
						}
					)
			except (ImportError, ValueError):
				pass

	fitz_document.close()
	return pages, images, page_snapshots, table_count


def _extract_ocr_text(image: np.ndarray) -> str:
	results, _ = OCR_ENGINE(image)
	if not results:
		return ""
	return "\n".join(str(result[1]).strip() for result in results if result[1]).strip()


def _format_tables(tables: list[list[list[str | None]]]) -> list[str]:
	formatted_tables = []
	for table in tables:
		rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
		rows = [row for row in rows if any(row)]
		if not rows:
			continue

		column_count = max(len(row) for row in rows)
		rows = [row + [""] * (column_count - len(row)) for row in rows]
		formatted = ["| " + " | ".join(rows[0]) + " |"]
		formatted.append("| " + " | ".join("---" for _ in range(column_count)) + " |")
		formatted.extend("| " + " | ".join(row) + " |" for row in rows[1:])
		formatted_tables.append("\n".join(formatted))
	return formatted_tables


def _combine_page_content(text: str, tables: list[str], ocr_text: str) -> str:
	sections = []
	if text:
		sections.append(text)
	if tables:
		sections.append("Tabel:\n" + "\n\n".join(tables))
	if ocr_text and _normalize(ocr_text) not in _normalize(text):
		sections.append("Teks hasil OCR visual:\n" + ocr_text)
	return "\n\n".join(sections).strip()


def _normalize(text: str) -> str:
	return re.sub(r"\s+", " ", text).strip().casefold()
