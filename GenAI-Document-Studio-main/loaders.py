from pathlib import Path
from typing import List
from langchain_core.documents import Document
from pypdf import PdfReader


class DocumentLoader:
    @staticmethod
    def load_txt(file_path: str) -> List[Document]:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": "txt"
                }
            )
        ]

    @staticmethod
    def load_md(file_path: str) -> List[Document]:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8", errors="ignore").strip()

        if not text:
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": "md"
                }
            )
        ]

    @staticmethod
    def load_pdf(file_path: str) -> List[Document]:
        path = Path(file_path)
        reader = PdfReader(file_path)
        docs = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                docs.append(
                    Document(
                        page_content=text.strip(),
                        metadata={
                            "source": str(path),
                            "file_name": path.name,
                            "file_type": "pdf",
                            "page": page_number
                        }
                    )
                )

        return docs

    @staticmethod
    def load_file(file_path: str) -> List[Document]:
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".txt":
            return DocumentLoader.load_txt(file_path)

        if suffix == ".md":
            return DocumentLoader.load_md(file_path)

        if suffix == ".pdf":
            return DocumentLoader.load_pdf(file_path)

        raise ValueError(f"Unsupported file type: {suffix}")