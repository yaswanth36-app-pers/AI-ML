from pypdf import PdfReader


def load_text(pdf_path="sample.pdf"):
    reader = PdfReader(pdf_path)
    return "\n".join(p.extract_text() or "" for p in reader.pages)


def chunk_text(text, size=500, overlap=100):
    if size <= 0:
        raise ValueError("size must be greater than 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be at least 0 and less than size")

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if not current_chunk:
            candidate = paragraph
        else:
            candidate = f"{current_chunk}\n{paragraph}"

        if len(candidate) > size and current_chunk:
            chunks.append(current_chunk)
            tail = current_chunk[-overlap:] if overlap > 0 else ""
            current_chunk = f"{tail}\n{paragraph}".strip() if tail else paragraph
        else:
            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def get_chunks(pdf_path="sample.pdf", size=500, overlap=100):
    text = load_text(pdf_path)
    return chunk_text(text, size=size, overlap=overlap)
