from pypdf import PdfReader

reader = PdfReader("sample.pdf")
pages = [p.extract_text() for p in reader.pages]

print("Number of pages:", len(pages))
print("First 500 chars of page 1:\n", pages[0][:500])