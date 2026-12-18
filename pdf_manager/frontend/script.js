const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#pdf-file");
const dropZone = document.querySelector("#drop-zone");
const fileLabel = document.querySelector("#file-label");
const submitButton = document.querySelector("#submit-button");
const buttonLabel = document.querySelector("#button-label");
const result = document.querySelector("#result");
const documentsList = document.querySelector("#documents-list");

function showFile(file) {
	if (!file) return;
	fileLabel.textContent = file.name;
	submitButton.disabled = false;
	result.hidden = true;
}

fileInput.addEventListener("change", () => showFile(fileInput.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
	dropZone.addEventListener(eventName, (event) => {
		event.preventDefault();
		dropZone.classList.add("is-dragging");
	});
}

for (const eventName of ["dragleave", "drop"]) {
	dropZone.addEventListener(eventName, (event) => {
		event.preventDefault();
		dropZone.classList.remove("is-dragging");
	});
}

dropZone.addEventListener("drop", (event) => {
	const [file] = event.dataTransfer.files;
	if (!file) return;
	const transfer = new DataTransfer();
	transfer.items.add(file);
	fileInput.files = transfer.files;
	showFile(file);
});

form.addEventListener("submit", async (event) => {
	event.preventDefault();
	const file = fileInput.files[0];
	if (!file) return;

	submitButton.disabled = true;
	buttonLabel.textContent = "Sedang memproses...";
	result.hidden = true;

	try {
		const body = new FormData();
		body.append("file", file);
		const response = await fetch("/api/upload", { method: "POST", body });
		const data = await response.json();
		if (!response.ok) throw new Error(data.detail || "PDF gagal diproses.");

		document.querySelector("#result-title").textContent = data.filename;
		document.querySelector("#page-badge").textContent = `${data.pages_saved} halaman · ${data.tables_found} tabel · ${data.ocr_pages} halaman OCR · ${data.images_saved} gambar`;
		const previewList = document.querySelector("#preview-list");
		previewList.replaceChildren();
		for (const page of data.preview) {
			const article = document.createElement("article");
			article.className = "preview-item";
			const label = document.createElement("span");
			label.className = "preview-page";
			label.textContent = `HALAMAN ${page.page}`;
			const text = document.createElement("p");
			text.textContent = page.text;
			article.append(label, text);
			previewList.append(article);
		}
		const imagePreviewList = document.querySelector("#image-preview-list");
		imagePreviewList.replaceChildren();
		for (const image of data.images) {
			const figure = document.createElement("figure");
			figure.className = "image-preview";
			const preview = document.createElement("img");
			preview.src = image.url;
			preview.alt = `Gambar hasil ekstraksi dari halaman ${image.page}`;
			preview.loading = "lazy";
			const caption = document.createElement("figcaption");
			caption.textContent = `HALAMAN ${image.page}`;
			figure.append(preview, caption);
			imagePreviewList.append(figure);
		}
		const pagePreviewList = document.querySelector("#page-preview-list");
		pagePreviewList.replaceChildren();
		for (const page of data.page_previews) {
			const figure = document.createElement("figure");
			figure.className = "page-preview";
			const preview = document.createElement("img");
			preview.src = page.url;
			preview.alt = `Snapshot penuh halaman ${page.page}`;
			preview.loading = "lazy";
			const caption = document.createElement("figcaption");
			caption.textContent = `HALAMAN PENUH ${page.page}`;
			figure.append(preview, caption);
			pagePreviewList.append(figure);
		}
		result.hidden = false;
		updateStatus(data.stored_pages);
		await loadDocuments();
	} catch (error) {
		result.hidden = false;
		document.querySelector("#result-title").textContent = error.message;
		document.querySelector("#page-badge").textContent = "Gagal";
		document.querySelector("#preview-list").replaceChildren();
	} finally {
		submitButton.disabled = !fileInput.files.length;
		buttonLabel.textContent = "Ekstrak dan simpan";
	}
});

function updateStatus(count) {
	document.querySelector("#database-count").textContent = `${count} halaman di ChromaDB`;
}

async function loadDocuments() {
	const response = await fetch("/api/documents");
	if (!response.ok) throw new Error("Daftar dokumen gagal dimuat.");
	const data = await response.json();
	documentsList.replaceChildren();
	document.querySelector("#document-total").textContent = `${data.documents.length} dokumen`;

	if (!data.documents.length) {
		const emptyState = document.createElement("p");
		emptyState.className = "empty-state";
		emptyState.textContent = "Belum ada PDF tersimpan.";
		documentsList.append(emptyState);
		return;
	}

	for (const documentInfo of data.documents) {
		const row = document.createElement("article");
		row.className = "document-row";
		const details = document.createElement("div");
		details.className = "document-details";
		const name = document.createElement("span");
		name.className = "document-name";
		name.textContent = documentInfo.filename;
		const pageCount = document.createElement("span");
		pageCount.className = "document-pages";
		pageCount.textContent = `${documentInfo.pages} halaman · ${documentInfo.tables} tabel · ${documentInfo.ocr_pages} halaman OCR · ${documentInfo.images} gambar`;
		details.append(name, pageCount);

		const deleteButton = document.createElement("button");
		deleteButton.className = "delete-button";
		deleteButton.type = "button";
		deleteButton.title = `Hapus ${documentInfo.filename}`;
		deleteButton.setAttribute("aria-label", `Hapus ${documentInfo.filename}`);
		deleteButton.innerHTML = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4 7h16m-10 4v6m4-6v6M6 7l1 13h10l1-13M9 7V4h6v3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
		deleteButton.addEventListener("click", () => removeDocument(documentInfo, deleteButton));
		row.append(details, deleteButton);
		documentsList.append(row);
	}
}

async function removeDocument(documentInfo, button) {
	if (!window.confirm(`Hapus ${documentInfo.filename}, teks, dan gambar hasil ekstraksi?`)) return;
	button.disabled = true;

	try {
		const response = await fetch(`/api/documents/${encodeURIComponent(documentInfo.id)}`, { method: "DELETE" });
		const data = await response.json();
		if (!response.ok) throw new Error(data.detail || "Dokumen gagal dihapus.");
		updateStatus(data.stored_pages);
		await loadDocuments();
	} catch (error) {
		window.alert(error.message);
		button.disabled = false;
	}
}

fetch("/api/status")
	.then((response) => response.json())
	.then((data) => updateStatus(data.stored_pages))
	.catch(() => {
		document.querySelector("#database-count").textContent = "Database tidak tersedia";
	});

loadDocuments().catch(() => {
	documentsList.replaceChildren();
	const errorState = document.createElement("p");
	errorState.className = "empty-state";
	errorState.textContent = "Daftar dokumen tidak dapat dimuat.";
	documentsList.append(errorState);
});
