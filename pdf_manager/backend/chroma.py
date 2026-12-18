import chromadb


def get_collection(database_path: str):
	client = chromadb.PersistentClient(path=database_path)
	return client.get_or_create_collection(name="pdf_pages")


def save_pages(
	collection,
	filename: str,
	document_id: str,
	pages: list[dict[str, int | str]],
) -> int:
	if pages:
		collection.add(
			ids=[f"{document_id}:{page['page']}" for page in pages],
			documents=[str(page["text"]) for page in pages],
			metadatas=[
				{
					"document_id": document_id,
					"filename": filename,
					"page": int(page["page"]),
					"kind": "page",
					"has_ocr": bool(page["ocr_used"]),
					"table_count": int(page["table_count"]),
					"snapshot_path": str(page["snapshot_path"]),
				}
				for page in pages
			],
		)
	return len(pages)


def save_page_snapshots(
	collection,
	filename: str,
	document_id: str,
	page_snapshots: list[dict[str, int | str]],
) -> int:
	if not page_snapshots:
		return 0

	collection.add(
		ids=[f"{document_id}:snapshot:{snapshot['page']}" for snapshot in page_snapshots],
		documents=[
			f"Visual snapshot of page {snapshot['page']} from {filename}. "
			f"Page content: {snapshot.get('context_text', '')}"
			for snapshot in page_snapshots
		],
		metadatas=[
			{
				"document_id": document_id,
				"filename": filename,
				"page": int(snapshot["page"]),
				"snapshot_path": str(snapshot["path"]),
				"image_data_base64": str(snapshot["data_base64"]),
				"media_type": str(snapshot["media_type"]),
				"kind": "page_snapshot",
			}
			for snapshot in page_snapshots
		],
	)
	return len(page_snapshots)


def save_images(
	collection,
	filename: str,
	document_id: str,
	images: list[dict[str, int | str]],
) -> int:
	if not images:
		return 0

	collection.add(
		ids=[f"{document_id}:image:{image['page']}:{image['index']}" for image in images],
		documents=[
			f"Embedded image {image['index']} from page {image['page']} in {filename}. "
			f"Page content: {image.get('context_text', '')}"
			for image in images
		],
		metadatas=[
			{
				"document_id": document_id,
				"filename": filename,
				"page": int(image["page"]),
				"image_path": str(image["path"]),
				"image_data_base64": str(image["data_base64"]),
				"media_type": str(image["media_type"]),
				"kind": "image",
			}
			for image in images
		],
	)
	return len(images)


def list_documents(collection) -> list[dict[str, str | int]]:
	data = collection.get(where={"kind": "page"}, include=["metadatas"])
	image_ids = collection.get(where={"kind": "image"}, include=[])["ids"]
	image_counts = {}
	for image_id in image_ids:
		document_id = image_id.split(":", 1)[0]
		image_counts[document_id] = image_counts.get(document_id, 0) + 1
	documents = {}

	for metadata in data["metadatas"]:
		document_id = metadata["document_id"]
		document = documents.setdefault(
			document_id,
			{
				"id": document_id,
				"filename": metadata["filename"],
				"pages": 0,
				"images": 0,
				"ocr_pages": 0,
				"tables": 0,
			},
		)
		document["pages"] += 1
		document["images"] = image_counts.get(document_id, 0)
		document["ocr_pages"] += bool(metadata.get("has_ocr"))
		document["tables"] += int(metadata.get("table_count", 0))

	return sorted(documents.values(), key=lambda document: str(document["filename"]).lower())


def delete_document_records(collection, document_id: str) -> int:
	ids = collection.get(where={"document_id": document_id}, include=[])["ids"]
	record_count = len(ids)
	if record_count:
		collection.delete(ids=ids)
	return record_count


def count_text_pages(collection) -> int:
	page_ids = collection.get(where={"kind": "page"}, include=[])["ids"]
	legacy_page_ids = collection.get(where={"kind": "text"}, include=[])["ids"]
	return len(page_ids) + len(legacy_page_ids)
