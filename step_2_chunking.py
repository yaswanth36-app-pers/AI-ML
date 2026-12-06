from pypdf import PdfReader

def chunk_text(text, size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

reader = PdfReader("sample.pdf")
full_text = "\n".join(p.extract_text() for p in reader.pages)

chunks = chunk_text(full_text)
print("Total chunks:", len(chunks))
for i, c in enumerate(chunks[:3]):
    print(f"\n--- chunk {i} ({len(c)} chars) ---\n{c}")