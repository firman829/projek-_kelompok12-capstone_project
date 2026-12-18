import base64
import gc
from io import BytesIO
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app
from app.services.ollama_client import OllamaStatus
from app.services.plant_rag_service import PlantRagService
from app.services.rag_store import RagStore


class FakeOllamaClient:
    def __init__(self, *, model_available: bool = True):
        self.default_model = "lfm3-omni"
        self.model_available = model_available
        self.unidentified = False
        self.non_leaf = False
        self.misidentify_sirih_as_alang = False
        self.calls: list[dict] = []

    async def check_status(self, model_name: str | None = None) -> OllamaStatus:
        target = model_name or self.default_model
        return OllamaStatus(
            connected=True,
            configured_model=target,
            resolved_model="lfm3-omni:latest" if self.model_available else None,
            model_available=self.model_available,
            available_models=["lfm3-omni:latest"] if self.model_available else [],
            error=None if self.model_available else "Model belum diunduh.",
        )

    async def chat(
        self,
        messages,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        json_format: bool = False,
        num_ctx: int = 8192,
        num_predict: int = 512,
    ) -> tuple[str, str]:
        self.calls.append(
            {
                "messages": messages,
                "json_format": json_format,
                "temperature": temperature,
            }
        )
        user_msg = messages[-1]
        has_images = bool(user_msg.get("images"))

        if (
            has_images
            and len(self.calls) == 2
            and self.misidentify_sirih_as_alang
        ):
            return (
                json.dumps(
                    {
                        "objek": "daun_tanaman",
                        "nama_umum": "Sirih",
                        "nama_latin": "Piper betle",
                        "famili": "Piperaceae",
                        "ciri_daun": "Daun lebar, ujung meruncing, permukaan mengilap.",
                        "keyakinan": "sedang",
                        "observasi_singkat": "Daun lebar berbentuk hati.",
                    }
                ),
                "lfm3-omni:latest",
            )

        if has_images and len(self.calls) == 1:
            if self.unidentified or self.non_leaf:
                common_name = "Tidak dapat dipastikan"
            elif self.misidentify_sirih_as_alang:
                common_name = "Alang-Alang"
            else:
                common_name = "Daun Sirih"
            return (
                json.dumps(
                    {
                        "objek": "bukan_daun" if self.non_leaf else "daun_tanaman",
                        "nama_umum": common_name,
                        "nama_latin": (
                            "-"
                            if self.unidentified or self.non_leaf
                            else "Imperata cylindrica"
                            if self.misidentify_sirih_as_alang
                            else "Piper betle"
                        ),
                        "famili": (
                            "-"
                            if self.unidentified or self.non_leaf
                            else "Poaceae"
                            if self.misidentify_sirih_as_alang
                            else "Arecaceae"
                        ),
                        "ciri_daun": "Daun berbentuk jantung, ujung meruncing, tulang daun melengkung.",
                        "kata_kunci_rag": (
                            ["daun hijau"]
                            if self.unidentified
                            else ["daun sirih", "piper betle", "antiseptik"]
                        ),
                        "keyakinan": "rendah" if self.unidentified else "tinggi",
                        "observasi_singkat": "Foto menunjukkan helai daun berbentuk hati khas Piper betle.",
                    }
                ),
                "lfm3-omni:latest",
            )

        if not has_images and any(
            "HASIL IDENTIFIKASI GAMBAR DARI PDF" in str(message.get("content", ""))
            or "HASIL PEMERIKSAAN FOTO" in str(message.get("content", ""))
            for message in messages
        ):
            prompt = "\n".join(str(message.get("content", "")) for message in messages)
            plant_name = "Alang-Alang" if "Alang-Alang (" in prompt else "Sirih"
            latin_name = (
                "Imperata cylindrica"
                if plant_name == "Alang-Alang"
                else "Piper betle"
            )
            return (
                f"Hasil identifikasi: {plant_name} ({latin_name}).\n\n"
                "Menurut PDF, penggunaan tradisional yang dicatat adalah untuk "
                "Obat kumur dan keluhan mulut.\n\n"
                "Cara yang tertulis di PDF: direbus dengan air sampai mendidih.\n\n"
                "Sumber: Tanaman_Obat_Nusantara.pdf, halaman 2.",
                "lfm3-omni:latest",
            )

        return (
            "Berdasarkan dokumen [Sumber: Tanaman_Obat_Nusantara.pdf, Hal. 2], "
            "daun sirih mengandung minyak atsiri dengan sifat antiseptik.\n\n"
            "Informasi ini bersifat edukatif dan bukan pengganti saran tenaga kesehatan.",
            "lfm3-omni:latest",
        )


def _create_sample_leaf_bytes() -> bytes:
    image = Image.new("RGB", (320, 240), color=(44, 110, 62))
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class BackendIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chroma_path = Path(self.temp_dir.name) / "chroma_db"
        self.app = create_app()
        self.rag_store = RagStore(self.chroma_path, collection_name="pdf_pages")
        collection = self.rag_store.get_collection()
        collection.add(
            ids=["doc1:1", "doc1:2"],
            documents=[
                "Kunyit (Curcuma longa) adalah rimpang yang mengandung kurkuminoid untuk membantu meredakan peradangan.",
                "2 SIRIH\nNama Latin : Piper betle\nFamili : Piperaceae\n"
                "Nama Daerah : Suruh\n"
                "Bahan Berkhasiat : Daun\n"
                "Khasiat dan Kegunaan : Obat kumur, napas bau, pendarahan gigi, batuk\n"
                "Resep Tradisional:\nSakit gigi berlubang\n"
                "Bahan : 1 lembar daun sirih\n"
                "Cara membuat : direbus dengan 2 gelas air sampai mendidih.\n"
                "Cara menggunakan : setelah dingin dipakai untuk berkumur.\n"
                "- Batuk\n"
                "\u0178 Ramuan: 2 lembar daun sirih\n"
                "\u0178 Cara pembuatan: direbus dengan 1 gelas air sampai mendidih.\n"
                "\u0178 Cara pernakaian: setelah dingin dipakai untuk berkumur.\n"
                "Daun Sirih (Piper betle) memiliki daun berbentuk jantung dan mengandung minyak atsiri fenol yang bersifat antiseptik alami untuk kesehatan mulut.",
            ],
            metadatas=[
                {
                    "document_id": "doc1",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 1,
                    "kind": "page",
                    "has_ocr": False,
                    "table_count": 0,
                    "snapshot_path": "doc1_p1.jpg",
                },
                {
                    "document_id": "doc1",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 2,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 1,
                    "snapshot_path": "doc1_p2.jpg",
                },
            ],
        )
        self.fake_ollama = FakeOllamaClient(model_available=True)
        self.app.state.rag_store = self.rag_store
        self.app.state.ollama_client = self.fake_ollama
        self.app.state.plant_service = PlantRagService(
            rag_store=self.rag_store,
            ollama_client=self.fake_ollama,
            default_top_k=3,
            max_distance=1.85,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.rag_store._client.clear_system_cache()
        self.rag_store = None
        gc.collect()
        self.temp_dir.cleanup()

    def test_health_and_documents_endpoints(self):
        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        health_data = health_resp.json()
        self.assertEqual(health_data["status"], "ok")
        self.assertTrue(health_data["model_available"])
        self.assertEqual(health_data["stored_pages"], 2)
        self.assertEqual(health_data["stored_documents"], 1)

        docs_resp = self.client.get("/api/documents")
        self.assertEqual(docs_resp.status_code, 200)
        docs_data = docs_resp.json()
        self.assertEqual(len(docs_data["documents"]), 1)
        self.assertEqual(docs_data["documents"][0]["filename"], "Tanaman_Obat_Nusantara.pdf")

    def test_search_retrieves_relevant_plant_page(self):
        resp = self.client.get("/api/search", params={"q": "khasiat daun sirih piper betle", "top_k": 2})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreaterEqual(data["count"], 1)
        self.assertEqual(data["results"][0]["page"], 2)

    def test_text_chat_answers_uses_from_plant_section(self):
        resp = self.client.post(
            "/api/chat",
            json={"question": "Apa khasiat daun sirih?", "history": []},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "qa")
        self.assertTrue(data["rag_used"])
        self.assertEqual(data["model"], "PDF grounded")
        self.assertGreaterEqual(len(data["sources"]), 1)
        self.assertEqual(data["sources"][0]["page"], 2)
        self.assertIn("Obat kumur", data["answer"])
        self.assertIn("Sumber: Tanaman Obat Nusantara.pdf, halaman 2", data["answer"])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_does_not_mix_usage_with_another_plant(self):
        response = self.client.post(
            "/api/chat",
            json={
                "question": "Apakah Sirih digunakan untuk infeksi saluran kemih?",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("PDF tidak mencatat penggunaan Sirih", data["answer"])
        self.assertIn("infeksi saluran kemih", data["answer"])
        self.assertNotIn("Alang-Alang", data["answer"])
        self.assertEqual([source["page"] for source in data["sources"]], [2])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_extracts_requested_recipe_fields(self):
        response = self.client.post(
            "/api/chat",
            json={
                "question": "Bagaimana cara membuat rebusan daun Sirih untuk berkumur?",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("Bahan: 1 lembar daun sirih", answer)
        self.assertIn("Cara membuat: direbus dengan 2 gelas air", answer)
        self.assertIn("Cara menggunakan: setelah dingin dipakai untuk berkumur", answer)
        self.assertIn("bagian \"Sakit gigi berlubang\"", answer)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_lists_recipe_options_for_general_recipe_question(self):
        response = self.client.post(
            "/api/chat",
            json={
                "question": "Apa saja resep daun Sirih yang tercatat di PDF?",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn('bagian "Sakit gigi berlubang"', answer)
        self.assertIn('bagian "Batuk"', answer)
        self.assertIn("Bahan: 1 lembar daun sirih", answer)
        self.assertIn("Bahan: 2 lembar daun sirih", answer)
        self.assertNotIn("Sebutkan tujuan yang Anda maksud", answer)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_lists_all_kunyit_recipes_for_general_method_question(self):
        self.rag_store.get_collection().add(
            ids=["kunyitdoc:50"],
            documents=[
                "43 KUNYIT\nNama Latin : Curcuma longa\nFamili : Zingiberaceae\n"
                "Resep tradisional :\n"
                "Luka dan kurap: Rimpang kunyit 1 jari; Daun asam 1 genggam; "
                "Air sedikit, Dipipis, Tempelkan pada luka dan diganti setiap 3 jam.\n"
                "Mencret: Rimpang kunyit 1/2 jari; Rasuk angin 1/2 sendok teh; "
                "Ketumbar 3 biji; Campuran ditumbuk; ditambah air 115 ml dan dididihkan; "
                "kemudian disaring, Diminum pagi dan sore.\n"
                "Nyeri haid: Rimpang kunyit 1 jari; Ketumbar 7 butir; "
                "Campuran ditumbuk; ditambah air 110 ml dan dididihkan; kemudian disaring.\n"
                "Sakit perut: Kunyit dibakar 1 jari; Ketumbar 7 biji; "
                "Campuran ditumbuk; ditambah air dan dididihkan sampai diperoleh secangkir."
            ],
            metadatas=[
                {
                    "document_id": "kunyitdoc",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 50,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "kunyitdoc_p50.jpg",
                }
            ],
        )

        response = self.client.post(
            "/api/chat",
            json={"question": "Bagaimana cara mengolah kunyit?", "history": []},
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        for recipe in ("Luka dan kurap", "Mencret", "Nyeri haid", "Sakit perut"):
            self.assertIn(f'bagian "{recipe}"', answer)
        self.assertIn("Rimpang kunyit 1/2 jari", answer)
        self.assertIn("Kunyit dibakar 1 jari", answer)
        self.assertNotIn("Sebutkan tujuan yang Anda maksud", answer)
        self.assertEqual(response.json()["sources"][0]["page"], 50)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_parses_bullet_recipe_and_ocr_field_labels(self):
        response = self.client.post(
            "/api/chat",
            json={
                "question": "Bagaimana resep Sirih untuk batuk?",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("bagian \"Batuk\"", answer)
        self.assertIn("Bahan: 2 lembar daun sirih", answer)
        self.assertIn("Cara membuat: direbus dengan 1 gelas air", answer)
        self.assertIn("Cara menggunakan: setelah dingin dipakai untuk berkumur", answer)
        self.assertNotIn("Sakit gigi berlubang", answer)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_answers_basic_fields_from_plant_entry(self):
        questions = {
            "Apa nama Latin Sirih?": "Piper betle",
            "Apa famili Sirih?": "Piperaceae",
            "Apa nama daerah Sirih?": "Suruh",
            "Bagian apa yang berkhasiat dari Sirih?": "Daun",
        }
        for question, expected in questions.items():
            with self.subTest(question=question):
                response = self.client.post(
                    "/api/chat",
                    json={"question": question, "history": []},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(expected, response.json()["answer"])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_answers_plant_traits_from_traits_pdf(self):
        self.rag_store.get_collection().add(
            ids=["doc2:10"],
            documents=[
                "Ciri-Ciri 54 Tanaman Obat\n"
                "47. Sirih (Piper betle)\n"
                " • Tanaman merambat.\n"
                " • Daunnya berbentuk hati.\n"
                " • Ujung daun meruncing.\n"
                "48. Kunyit (Curcuma longa)\n"
                " • Daunnya lebar."
            ],
            metadatas=[
                {
                    "document_id": "doc2",
                    "filename": "Ciri_Ciri_54_Tanaman_Obat.pdf",
                    "page": 10,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "doc2_p10.jpg",
                }
            ],
        )
        response = self.client.post(
            "/api/chat",
            json={"question": "Apa ciri-ciri daun Sirih?", "history": []},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("Daunnya berbentuk hati", data["answer"])
        self.assertIn("Sumber: Ciri Ciri 54 Tanaman Obat.pdf, halaman 10", data["answer"])
        self.assertEqual(data["sources"][0]["filename"], "Ciri_Ciri_54_Tanaman_Obat.pdf")
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_parses_inline_recipe_without_mixing_adjacent_use(self):
        self.rag_store.get_collection().add(
            ids=["doc3:1"],
            documents=[
                "MENGKUDU\nNama Latin : Morinda citrifolia\n"
                "Famili : Rubiaceae\n"
                "Khasiat dan Kegunaan : Amandel, sariawan, hipertensi\n"
                "Resep tradisional:\n"
                "Amandel : buah mengkudu (parut) 1 buah; air matang 100 ml, "
                "diseduh lalu beningannya ditambah madu satu sendok teh, untuk berkumur.\n"
                "Sariawan : buah mengkudu (parut) 1 buah; buah pisang batu 2 buah; "
                "air 110 ml, diseduh, diminum 1 kali sehari 100 ml.\n"
                "Hipertensi:\nBahan: 2 buah mengkudu dan 1 sendok makan madu.\n"
                "Cara membuat: buah mengkudu diperas untuk diambil airnya, "
                "kemudian dicampur dengan madu sampai merata dan disaring.\n"
                "Cara menggunakan: diminum dan diulangi 2 hari sekali."
            ],
            metadatas=[
                {
                    "document_id": "doc3",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 3,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "doc3_p3.jpg",
                }
            ],
        )

        response = self.client.post(
            "/api/chat",
            json={
                "question": "Bagaimana cara membuat ramuan Mengkudu untuk amandel?",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("bagian \"Amandel\"", answer)
        self.assertIn("buah mengkudu (parut) 1 buah", answer)
        self.assertIn("untuk berkumur", answer)
        self.assertNotIn("Hipertensi", answer)
        self.assertNotIn("Sariawan", answer)
        self.assertEqual(self.fake_ollama.calls, [])

        serious_response = self.client.post(
            "/api/chat",
            json={
                "question": "Bagaimana resep Mengkudu untuk hipertensi?",
                "history": [],
            },
        )
        self.assertEqual(serious_response.status_code, 200)
        serious_answer = serious_response.json()["answer"]
        self.assertIn("bukan pengobatan yang terbukti", serious_answer)
        self.assertIn("konsultasikan dengan tenaga kesehatan", serious_answer)
        self.assertNotIn("Cara membuat:", serious_answer)

    def test_text_chat_lists_unlabeled_recipe_sections(self):
        self.rag_store.get_collection().add(
            ids=["doc3:1"],
            documents=[
                "MENGKUDU\nNama Latin : Morinda citrifolia\nFamili : Rubiaceae\n"
                "Resep tradisional:\n"
                "Amandel : buah mengkudu (parut) 1 buah; air matang 100 ml, diseduh.\n"
                "Sariawan : buah mengkudu (parut) 1 buah; air 110 ml, diseduh."
            ],
            metadatas=[
                {
                    "document_id": "doc3",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 3,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "doc3_p3.jpg",
                }
            ],
        )
        response = self.client.post(
            "/api/chat",
            json={"question": "Apa saja resep Mengkudu di PDF?", "history": []},
        )
        self.assertEqual(response.status_code, 200)
        answer = response.json()["answer"]
        self.assertIn("Amandel", answer)
        self.assertIn("Sariawan", answer)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_generic_text_chat_still_uses_the_model(self):
        response = self.client.post(
            "/api/chat",
            json={
                "question": "Jelaskan perbedaan tanaman herbal dan tanaman hias.",
                "history": [],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "lfm3-omni:latest")
        self.assertEqual(len(self.fake_ollama.calls), 1)

    def test_multimodal_identify_and_qa_single_vision_call_with_rag(self):
        leaf_bytes = _create_sample_leaf_bytes()
        resp = self.client.post(
            "/api/ask",
            data={"question": "Identifikasi daun ini dan jelaskan khasiat serta cara pengolahannya"},
            files={"image": ("daun_sirih.png", leaf_bytes, "image/png")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "identify_and_qa")
        self.assertTrue(data["rag_used"])
        self.assertIsNotNone(data["identification"])
        self.assertEqual(data["identification"]["nama_umum"], "Sirih")
        self.assertEqual(data["identification"]["nama_latin"], "Piper betle")
        self.assertEqual(data["identification"]["famili"], "Piperaceae")
        self.assertEqual(data["identification"]["keyakinan"], "tinggi")
        self.assertGreaterEqual(len(data["sources"]), 1)
        self.assertEqual(len(self.fake_ollama.calls), 1)
        self.assertTrue(self.fake_ollama.calls[0]["messages"][-1].get("images"))
        self.assertIn(
            "Sirih (Piper betle)",
            self.fake_ollama.calls[0]["messages"][-1]["content"],
        )
        self.assertIn("PDF mencatat kegunaan tradisional Sirih", data["answer"])
        self.assertIn("Obat kumur", data["answer"])
        self.assertIn("PDF memuat beberapa resep tradisional Sirih", data["answer"])
        self.assertIn('bagian "Sakit gigi berlubang"', data["answer"])
        self.assertIn('bagian "Batuk"', data["answer"])
        self.assertNotIn("Sebutkan tujuan yang Anda maksud", data["answer"])
        self.assertNotIn("[Sumber:", data["answer"])

    def test_sirih_traits_correct_an_initial_alang_alang_prediction(self):
        self.fake_ollama.misidentify_sirih_as_alang = True
        self.rag_store.get_collection().add(
            ids=["doc2:1"],
            documents=[
                "Ciri-Ciri 54 Tanaman Obat\n"
                "1. Alang-alang (Imperata cylindrica)\n"
                " • Tumbuh berupa rumput liar yang berumpun.\n"
                " • Daunnya panjang, sempit, dan runcing.\n"
                " • Tepi daun terasa kasar dan tajam.\n"
                "47. Sirih (Piper betle)\n"
                " • Tanaman merambat.\n"
                " • Daunnya berbentuk hati.\n"
                " • Ujung daun meruncing.\n"
                " • Permukaan daun mengilap."
            ],
            metadatas=[
                {
                    "document_id": "doc2",
                    "filename": "Ciri_Ciri_54_Tanaman_Obat.pdf",
                    "page": 1,
                    "kind": "page",
                    "has_ocr": False,
                    "table_count": 0,
                    "snapshot_path": "doc2_p1.jpg",
                }
            ],
        )

        resp = self.client.post(
            "/api/ask",
            data={"question": "Identifikasi daun ini"},
            files={"image": ("sirih.png", _create_sample_leaf_bytes(), "image/png")},
        )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["identification"]["nama_umum"], "Sirih")
        self.assertEqual(data["identification"]["nama_latin"], "Piper betle")
        self.assertEqual(data["identification"]["famili"], "Piperaceae")
        self.assertEqual(len(self.fake_ollama.calls), 2)
        self.assertIn(2, [source["page"] for source in data["sources"]])
        verification_prompt = self.fake_ollama.calls[1]["messages"][-1]["content"]
        self.assertIn("Daunnya berbentuk hati", verification_prompt)
        self.assertIn("Daunnya panjang, sempit, dan runcing", verification_prompt)

    def test_exact_pdf_leaf_image_matches_index_and_answers_without_ollama(self):
        image_bytes = _create_sample_leaf_bytes()
        self.rag_store.get_collection().add(
            ids=["doc1:image:2:1"],
            documents=[
                "Embedded image 1 from page 2. Page content: "
                "2 SIRIH Nama Latin : Piper betle Famili : Piperaceae"
            ],
            metadatas=[
                {
                    "document_id": "doc1",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 2,
                    "image_path": "sirih.jpg",
                    "image_data_base64": base64.b64encode(image_bytes).decode("ascii"),
                    "kind": "image",
                }
            ],
        )

        resp = self.client.post(
            "/api/ask",
            data={"question": "Identifikasi daun ini"},
            files={"image": ("sirih.png", image_bytes, "image/png")},
        )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["identification"]["nama_umum"], "Sirih")
        self.assertEqual(data["identification"]["nama_latin"], "Piper betle")
        self.assertEqual(data["model"], "PDF grounded")
        self.assertEqual(data["sources"][0]["page"], 2)
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_follow_up_uses_previous_plant_in_pdf_search(self):
        history = [
            {"role": "user", "content": "Ini tanaman apa?"},
            {
                "role": "assistant",
                "content": "Hasil identifikasi: Sirih (Piper betle).",
            },
        ]
        with patch.object(
            self.rag_store,
            "search_plant_section",
            wraps=self.rag_store.search_plant_section,
        ) as search:
            resp = self.client.post(
                "/api/chat",
                json={
                    "question": "Bagaimana cara mengolahnya?",
                    "history": history,
                },
            )

        self.assertEqual(resp.status_code, 200)
        self.assertIn("Sirih", search.call_args.args[0])
        self.assertIn("cara mengolahnya", search.call_args.args[2].casefold())
        self.assertEqual(resp.json()["sources"][0]["page"], 2)

    def test_unidentified_image_does_not_show_unrelated_rag_results(self):
        self.fake_ollama.unidentified = True
        resp = self.client.post(
            "/api/ask",
            files={"image": ("unknown.png", _create_sample_leaf_bytes(), "image/png")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["rag_used"])
        self.assertEqual(data["sources"], [])
        self.assertIn("belum bisa memastikan nama tanaman", data["answer"])

    def test_non_leaf_image_is_not_matched_to_a_catalog_plant(self):
        self.fake_ollama.non_leaf = True
        resp = self.client.post(
            "/api/ask",
            files={"image": ("unknown.png", _create_sample_leaf_bytes(), "image/png")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["identification"]["nama_umum"], "Tidak dapat dipastikan")
        self.assertEqual(data["identification"]["ciri_daun"], "-")
        self.assertEqual(data["identification"]["keyakinan"], "tidak_diketahui")
        self.assertFalse(data["rag_used"])
        self.assertEqual(data["sources"], [])
        self.assertEqual(
            data["visual_observation"],
            "Objek gambar tidak dapat dipastikan sebagai daun tanaman.",
        )

    def test_ask_rejects_invalid_history_items(self):
        resp = self.client.post(
            "/api/ask",
            data={"history": '[{"role":"invalid","content":"hello"}]'},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(
            resp.json()["detail"],
            "Format item riwayat percakapan tidak valid.",
        )

    def test_degraded_health_when_model_missing(self):
        self.fake_ollama.model_available = False
        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        health_data = health_resp.json()
        self.assertEqual(health_data["status"], "degraded")
        self.assertFalse(health_data["model_available"])

    def test_text_chat_lists_catalog_inventory(self):
        response = self.client.post(
            "/api/chat",
            json={"question": "Tanaman apa saja yang ada di database?", "history": []},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["model"], "PDF grounded")
        self.assertIn("Sirih (Piper betle)", data["answer"])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_condition_lookup_and_synonyms(self):
        self.rag_store.get_collection().add(
            ids=["doc_sambiloto:1"],
            documents=[
                "73 SAMBILOTO\nNama Latin : Andrographys paniculata\n"
                "Nama daerah : Sambiloto\nFamili : Acanthaceae\n"
                "Khasiat dan Kegunaan : Febrifuga, Amara, Vermifuga\n"
                "Resep tradisional:\n"
                "Kencing manis : Daun sambiloto 25 helai; Air 110 ml, Direbus sampai mendidih."
            ],
            metadatas=[
                {
                    "document_id": "doc_sambiloto",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 80,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "sambiloto_p80.jpg",
                }
            ],
        )
        batuk_resp = self.client.post(
            "/api/chat",
            json={
                "question": "Tanaman apa yang bisa mengobati batuk?",
                "history": [
                    {"role": "user", "content": "Apa khasiat kunyit?"},
                    {"role": "assistant", "content": "Kunyit bermanfaat."},
                ],
            },
        )
        self.assertEqual(batuk_resp.status_code, 200)
        self.assertIn("Sirih (Piper betle)", batuk_resp.json()["answer"])

        diab_resp = self.client.post(
            "/api/chat",
            json={"question": "Tanaman apa yang cocok untuk diabetes?", "history": []},
        )
        self.assertEqual(diab_resp.status_code, 200)
        self.assertIn("Sambiloto (Andrographys paniculata)", diab_resp.json()["answer"])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_answers_safety_and_pregnancy_warnings(self):
        self.rag_store.get_collection().add(
            ids=["doc_warn:1"],
            documents=[
                "93 TEMBELEKAN\nNama Latin : Lantana camara\nFamili : Verbenaceae\n"
                "Khasiat dan Kegunaan : Influenza, rematik\n"
                "Perhatian :\n- Kelebihan dosis menyebabkan pusing.\n"
                "- Wanita hamil: tidak boleh, kematian janin!"
            ],
            metadatas=[
                {
                    "document_id": "doc_warn",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 100,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "tembelekan_p100.jpg",
                }
            ],
        )
        resp = self.client.post(
            "/api/chat",
            json={"question": "Apakah tembelekan aman untuk ibu hamil?", "history": []},
        )
        self.assertEqual(resp.status_code, 200)
        answer = resp.json()["answer"]
        self.assertIn("Wanita hamil: tidak boleh, kematian janin", answer)
        self.assertEqual(self.fake_ollama.calls, [])

        safe_sirih = self.client.post(
            "/api/chat",
            json={"question": "Apa efek samping daun sirih?", "history": []},
        )
        self.assertEqual(safe_sirih.status_code, 200)
        self.assertIn("belum mencantumkan catatan efek samping", safe_sirih.json()["answer"])
        self.assertEqual(self.fake_ollama.calls, [])

    def test_text_chat_handles_aliases_ocr_colon_and_manfaat_label(self):
        self.rag_store.get_collection().add(
            ids=["doc_extra:1", "doc_extra:2"],
            documents=[
                "7Buku Saku Tanaman OBAT\n\nTeks hasil OCR visual:\n"
                "BABADOTAN\nNama Latin\n\uff1aAgeratum conyzoides\n"
                "Nama daerah\nBabadotan\nFamili\nAsteraceae\n"
                "Khasiat dan Kegunaan\nSelesma, bisul, eksim, luka",
                "37 KELOR\nNama Latin : Moringa oleifera\nFamili : Moringaceae\n"
                "Manfaat dan Kegunaan : Menurunkan kadar gula darah, mengatasi peradangan.",
            ],
            metadatas=[
                {
                    "document_id": "doc_extra",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 14,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "babadotan_p14.jpg",
                },
                {
                    "document_id": "doc_extra",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 44,
                    "kind": "page",
                    "has_ocr": False,
                    "table_count": 0,
                    "snapshot_path": "kelor_p44.jpg",
                },
            ],
        )
        bab_resp = self.client.post(
            "/api/chat",
            json={"question": "Apa khasiat babadotan?", "history": []},
        )
        self.assertEqual(bab_resp.status_code, 200)
        self.assertIn("Selesma, bisul, eksim, luka", bab_resp.json()["answer"])

        kelor_resp = self.client.post(
            "/api/chat",
            json={"question": "Apa manfaat daun kelor?", "history": []},
        )
        self.assertEqual(kelor_resp.status_code, 200)
        self.assertIn("Menurunkan kadar gula darah", kelor_resp.json()["answer"])

        suruh_resp = self.client.post(
            "/api/chat",
            json={"question": "Apa khasiat suruh?", "history": []},
        )
        self.assertEqual(suruh_resp.status_code, 200)
        self.assertIn("Obat kumur", suruh_resp.json()["answer"])

    def test_text_chat_mengolah_stemming_and_unlisted_plant(self):
        mengolah_resp = self.client.post(
            "/api/chat",
            json={"question": "Bagaimana cara mengolah daun Sirih?", "history": []},
        )
        self.assertEqual(mengolah_resp.status_code, 200)
        self.assertNotIn("mengo", mengolah_resp.json()["answer"])
        self.assertIn("Sakit gigi berlubang", mengolah_resp.json()["answer"])

        unlisted_resp = self.client.post(
            "/api/chat",
            json={"question": "Cara merebus daun sirsak?", "history": []},
        )
        self.assertEqual(unlisted_resp.status_code, 200)
        self.assertEqual(unlisted_resp.json()["sources"], [])
        self.assertFalse(unlisted_resp.json()["rag_used"])
        self.assertIn("CATATAN KATALOG", self.fake_ollama.calls[-1]["messages"][-1]["content"])

    def test_text_chat_combined_traits_uses_and_multi_plant_comparison(self):
        self.rag_store.get_collection().add(
            ids=["doc2:10", "doc_k:1"],
            documents=[
                "Ciri-Ciri 54 Tanaman Obat\n"
                "47. Sirih (Piper betle)\n"
                " • Daunnya berbentuk hati.\n",
                "43 KUNYIT\nNama Latin : Curcuma domestica\nFamili : Zingiberaceae\n"
                "Khasiat dan Kegunaan : Mengecilkan pori, anti hama.",
            ],
            metadatas=[
                {
                    "document_id": "doc2",
                    "filename": "Ciri_Ciri_54_Tanaman_Obat.pdf",
                    "page": 10,
                    "kind": "page",
                    "has_ocr": True,
                    "table_count": 0,
                    "snapshot_path": "doc2_p10.jpg",
                },
                {
                    "document_id": "doc_k",
                    "filename": "Tanaman_Obat_Nusantara.pdf",
                    "page": 50,
                    "kind": "page",
                    "has_ocr": False,
                    "table_count": 0,
                    "snapshot_path": "kunyit_p50.jpg",
                },
            ],
        )
        combined = self.client.post(
            "/api/chat",
            json={"question": "Apa ciri-ciri dan khasiat daun Sirih?", "history": []},
        )
        self.assertEqual(combined.status_code, 200)
        self.assertIn("Daunnya berbentuk hati", combined.json()["answer"])
        self.assertIn("Obat kumur", combined.json()["answer"])

        compare = self.client.post(
            "/api/chat",
            json={"question": "Apa perbedaan sirih dan kunyit?", "history": []},
        )
        self.assertEqual(compare.status_code, 200)
        pages = {src["page"] for src in compare.json()["sources"]}
        self.assertIn(2, pages)
        self.assertIn(50, pages)


if __name__ == "__main__":
    unittest.main()
