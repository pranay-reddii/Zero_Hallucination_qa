
from pypdf import PdfReader

# Step 1: Give the PDF file location
pdf_path = "data/northstar_fictional_knowledge_base_paragraphs.pdf"

# Step 2: Open the PDF
reader = PdfReader(pdf_path)

# Step 3: Find the number of pages
print("Total pages:", len(reader.pages))

# Step 4: Extract text from every page
full_text = ""

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    if text:
        full_text += text + "\n"

    print(f"Extracted page {page_number}")

# Step 5: Display the extracted text
print("\n--- EXTRACTED PDF CONTENT ---\n")
print(full_text)

# Step 6: Save extracted text into a text file
with open("extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(full_text)

print("\nPDF extraction completed successfully!")
