
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Read the extracted PDF text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Original text length:", len(text))

# Step 2: Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Step 3: Split the text
chunks = text_splitter.split_text(text)

# Step 4: Display the results
print("\nTotal number of chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\n----- CHUNK {index} -----")
    print(chunk)
    print("Chunk length:", len(chunk))

# Step 5: Save chunks into a text file
with open("chunks_output.txt", "w", encoding="utf-8") as file:
    for index, chunk in enumerate(chunks, start=1):
        file.write(f"\n----- CHUNK {index} -----\n")
        file.write(chunk + "\n")

print("\nChunking completed successfully!")
