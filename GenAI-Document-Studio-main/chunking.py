from typing import List
import re
from langchain_core.documents import Document


class ChunkingService:
    @staticmethod
    def _clean_text(text: str) -> str:
        if not text:
            return ""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _normalize_chunks(chunks: List[str]) -> List[str]:
        return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]

    @staticmethod
    def _word_safe_overlap(previous_chunk: str, overlap: int) -> str:
        if overlap <= 0 or not previous_chunk:
            return ""

        tail = previous_chunk[-overlap:].strip()
        first_space = tail.find(" ")
        if first_space != -1:
            tail = tail[first_space + 1:].strip()
        return tail

    @staticmethod
    def _apply_overlap(chunks: List[str], overlap: int) -> List[str]:
        if overlap <= 0 or len(chunks) <= 1:
            return ChunkingService._normalize_chunks(chunks)

        overlapped_chunks = []
        previous_chunk = ""

        for i, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if not chunk:
                continue

            if i == 0:
                overlapped_chunks.append(chunk)
            else:
                overlap_text = ChunkingService._word_safe_overlap(previous_chunk, overlap)
                combined = f"{overlap_text} {chunk}".strip() if overlap_text else chunk
                overlapped_chunks.append(combined)

            previous_chunk = chunk

        return ChunkingService._normalize_chunks(overlapped_chunks)

    @staticmethod
    def fixed_size_chunking(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        text = ChunkingService._clean_text(text)
        if not text:
            return []

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if overlap >= chunk_size:
            overlap = 0

        chunks = []
        start = 0
        step = chunk_size - overlap if chunk_size > overlap else chunk_size

        while start < len(text):
            end = start + chunk_size

            if end < len(text):
                while end > start and end < len(text) and text[end] not in [" ", "\n", ".", ",", "!", "?"]:
                    end -= 1
                if end == start:
                    end = start + chunk_size

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start += step

        return ChunkingService._normalize_chunks(chunks)

    @staticmethod
    def sentence_chunking(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        text = ChunkingService._clean_text(text)
        if not text:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= chunk_size:
                current_chunk = f"{current_chunk} {sentence}".strip() if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return ChunkingService._apply_overlap(chunks, overlap)

    @staticmethod
    def paragraph_chunking(text: str, chunk_size: int = 700, overlap: int = 50) -> List[str]:
        text = ChunkingService._clean_text(text)
        if not text:
            return []

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            if len(paragraph) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""

                split_parts = ChunkingService.sentence_chunking(
                    paragraph,
                    chunk_size=chunk_size,
                    overlap=0
                )
                chunks.extend(split_parts)
                continue

            if len(current_chunk) + len(paragraph) + 2 <= chunk_size:
                current_chunk = f"{current_chunk}\n\n{paragraph}".strip() if current_chunk else paragraph
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph

        if current_chunk:
            chunks.append(current_chunk.strip())

        return ChunkingService._apply_overlap(chunks, overlap)

    @staticmethod
    def sliding_window_chunking(text: str, chunk_size: int = 500, overlap: int = 150) -> List[str]:
        return ChunkingService.fixed_size_chunking(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap
        )

    @staticmethod
    def recursive_chunking(
        text: str,
        chunk_size: int = 500,
        overlap: int = 50,
        separators: List[str] = None
    ) -> List[str]:
        text = ChunkingService._clean_text(text)
        if not text:
            return []

        if separators is None:
            separators = ["\n\n", "\n", ". ", " "]

        def split_recursively(content: str, sep_index: int = 0) -> List[str]:
            content = content.strip()
            if not content:
                return []

            if len(content) <= chunk_size:
                return [content]

            if sep_index >= len(separators):
                return ChunkingService.fixed_size_chunking(
                    content,
                    chunk_size=chunk_size,
                    overlap=0
                )

            separator = separators[sep_index]
            parts = content.split(separator)

            if len(parts) == 1:
                return split_recursively(content, sep_index + 1)

            chunks = []
            current = ""

            for part in parts:
                part = part.strip()
                if not part:
                    continue

                candidate = f"{current}{separator}{part}".strip() if current else part

                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current.strip())

                    if len(part) > chunk_size:
                        chunks.extend(split_recursively(part, sep_index + 1))
                        current = ""
                    else:
                        current = part

            if current:
                chunks.append(current.strip())

            return chunks

        chunks = split_recursively(text)
        return ChunkingService._apply_overlap(chunks, overlap)

    @staticmethod
    def chunk_text(
        text: str,
        strategy: str = "recursive",
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
        strategy = strategy.lower().strip()

        if strategy == "fixed-size":
            return ChunkingService.fixed_size_chunking(text, chunk_size, overlap)
        if strategy == "recursive":
            return ChunkingService.recursive_chunking(text, chunk_size, overlap)
        if strategy == "sentence":
            return ChunkingService.sentence_chunking(text, chunk_size, overlap)
        if strategy == "paragraph":
            return ChunkingService.paragraph_chunking(text, chunk_size, overlap)
        if strategy == "sliding-window":
            return ChunkingService.sliding_window_chunking(text, chunk_size, overlap)

        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    @staticmethod
    def chunk_documents(
        documents: List[Document],
        strategy: str = "recursive",
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[Document]:
        all_chunks = []

        for doc in documents:
            text = doc.page_content
            metadata = dict(doc.metadata) if doc.metadata else {}

            chunks = ChunkingService.chunk_text(
                text=text,
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap
            )

            for i, chunk in enumerate(chunks):
                chunk_metadata = dict(metadata)
                chunk_metadata["chunk_index"] = i
                chunk_metadata["chunking_strategy"] = strategy
                chunk_metadata["chunk_size"] = chunk_size
                chunk_metadata["chunk_overlap"] = overlap

                all_chunks.append(
                    Document(
                        page_content=chunk,
                        metadata=chunk_metadata
                    )
                )

        return all_chunks