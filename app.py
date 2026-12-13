
import os
import json
import numpy as np
import faiss
import streamlit as st

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# PDF is loaded directly from this location.
PDF_PATH = "data/northstar_fictional_knowledge_base_paragraphs.pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 5

# Initial retrieval threshold. Tune using your test dataset.
MIN_SIMILARITY = 0.25

ABSTENTION = "Not found in the provided source"


# ==========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📚",
    layout="wide"
)


# ==========================================================
# 3. LOAD MODELS
# ==========================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_groq_client():

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing in .env")

    return Groq(api_key=GROQ_API_KEY)


embedding_model = load_embedding_model()
groq_client = load_groq_client()


# ==========================================================
# 4. PDF TEXT EXTRACTION
# ==========================================================

def extract_pdf(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    reader = PdfReader(pdf_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "page": page_number,
                "text": text.strip()
            })

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF."
        )

    return documents


# ==========================================================
# 5. TEXT CHUNKING
# ==========================================================

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = []

    for document in documents:

        page_chunks = splitter.split_text(
            document["text"]
        )

        for chunk in page_chunks:

            chunks.append({
                "chunk_id": len(chunks),
                "page": document["page"],
                "text": chunk
            })

    return chunks


# ==========================================================
# 6. GENERATE EMBEDDINGS
# ==========================================================

def generate_embeddings(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(
        embeddings,
        dtype="float32"
    )


# ==========================================================
# 7. CREATE FAISS VECTOR DATABASE
# ==========================================================

def create_vector_database(embeddings):

    dimension = embeddings.shape[1]

    # Normalized vectors + inner product = cosine similarity
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# ==========================================================
# 8. BUILD KNOWLEDGE BASE
# ==========================================================

@st.cache_resource
def build_knowledge_base(pdf_path):

    # Extract PDF
    documents = extract_pdf(pdf_path)

    # Create chunks
    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Create FAISS index
    index = create_vector_database(embeddings)

    return chunks, index


# ==========================================================
# 9. RETRIEVE RELEVANT CHUNKS
# ==========================================================

def retrieve_chunks(question, chunks, index):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    k = min(TOP_K, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        k
    )

    retrieved_chunks = []

    for rank, chunk_index in enumerate(indices[0]):

        if chunk_index == -1:
            continue

        similarity = float(scores[0][rank])

        retrieved_chunks.append({
            "chunk_id": chunks[chunk_index]["chunk_id"],
            "page": chunks[chunk_index]["page"],
            "text": chunks[chunk_index]["text"],
            "score": similarity
        })

    if not retrieved_chunks:
        return []

    # Reject weak retrieval results.
    if retrieved_chunks[0]["score"] < MIN_SIMILARITY:
        return []

    relevant_chunks = [
        item
        for item in retrieved_chunks
        if item["score"] >= MIN_SIMILARITY
    ]

    return relevant_chunks


# ==========================================================
# 10. GENERATE ANSWER USING GROQ
# ==========================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return None

    context = ""

    for chunk in retrieved_chunks:

        context += f"""
CHUNK ID: {chunk["chunk_id"]}
PAGE NUMBER: {chunk["page"]}
CONTENT: {chunk["text"]}

"""

    system_prompt = f"""
You are a strict document question-answering assistant.

Answer the question using ONLY the supplied source context.

STRICT RULES:

1. Do not use external knowledge.
2. Do not invent facts.
3. Do not make assumptions.
4. Answer only when the source explicitly supports the answer.
5. If the answer is unavailable, return exactly:
   {ABSTENTION}
6. Provide an exact quotation copied from the source.
7. Mention the chunk ID containing the quotation.
8. Never modify the quotation.
9. If insufficient evidence exists, use an empty quote
   and null chunk_id.

Return valid JSON with exactly these fields:

{{
    "answer": "Your answer",
    "quote": "Exact supporting quotation",
    "chunk_id": 0
}}

For an unavailable answer:

{{
    "answer": "{ABSTENTION}",
    "quote": "",
    "chunk_id": null
}}
"""

    user_prompt = f"""
SOURCE CONTEXT:

{context}

QUESTION:

{question}

Answer strictly using the supplied source context.
Return JSON only.
"""

    response = groq_client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0,

        response_format={
            "type": "json_object"
        },

        max_completion_tokens=600
    )

    response_text = response.choices[0].message.content

    try:

        result = json.loads(response_text)

        return result

    except (json.JSONDecodeError, TypeError):

        return None


# ==========================================================
# 11. VERIFY ANSWER AND QUOTATION
# ==========================================================

def validate_answer(result, retrieved_chunks):

    if not isinstance(result, dict):
        return ABSTENTION, "", None

    answer = result.get("answer")
    quote = result.get("quote")
    chunk_id = result.get("chunk_id")

    if not isinstance(answer, str):
        return ABSTENTION, "", None

    if answer.strip() == ABSTENTION:
        return ABSTENTION, "", None

    if not isinstance(quote, str) or not quote.strip():
        return ABSTENTION, "", None

    if not isinstance(chunk_id, int) or isinstance(chunk_id, bool):
        return ABSTENTION, "", None

    # Find the exact retrieved chunk.
    source_chunk = next(
        (
            chunk for chunk in retrieved_chunks
            if chunk["chunk_id"] == chunk_id
        ),
        None
    )

    if source_chunk is None:
        return ABSTENTION, "", None

    # Verify that the exact quote exists in the chunk.
    if quote.strip() not in source_chunk["text"]:
        return ABSTENTION, "", None

    return answer.strip(), quote.strip(), source_chunk


# ==========================================================
# 12. LOAD PDF AND BUILD RAG PIPELINE
# ==========================================================

st.title("📚 Document Question Answering")

st.caption(
    "Ask questions from the provided PDF. "
    "Answers must be supported by source evidence."
)

try:

    with st.spinner("Loading PDF and building knowledge base..."):

        chunks, faiss_index = build_knowledge_base(
            PDF_PATH
        )

    st.success(
        f"Knowledge base ready | "
        f"{len(chunks)} chunks indexed"
    )

except Exception as error:

    st.error(f"Knowledge base error: {error}")

    st.stop()


# ==========================================================
# 13. QUESTION INPUT
# ==========================================================

st.divider()

question = st.text_input(
    "Ask your question",
    placeholder="How many annual leave days does the company provide?"
)

ask_button = st.button(
    "Get Answer",
    type="primary"
)


# ==========================================================
# 14. RAG QUESTION ANSWERING
# ==========================================================

if ask_button:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Retrieving evidence and generating answer..."):

                # Retrieve relevant chunks
                retrieved_chunks = retrieve_chunks(
                    question,
                    chunks,
                    faiss_index
                )

                if not retrieved_chunks:

                    answer = ABSTENTION
                    quote = ""
                    source_chunk = None

                else:

                    # Generate response using Groq
                    result = generate_answer(
                        question,
                        retrieved_chunks
                    )

                    # Validate generated response
                    answer, quote, source_chunk = validate_answer(
                        result,
                        retrieved_chunks
                    )

            # Display answer
            st.subheader("Answer")

            st.write(answer)

            # Display supporting evidence
            if quote and source_chunk:

                st.success("Supporting quotation verified.")

                st.subheader("Source Evidence")

                st.info(f'"{quote}"')

                st.caption(
                    f"Page: {source_chunk['page']} | "
                    f"Chunk ID: {source_chunk['chunk_id']}"
                )

            else:

                st.warning(
                    "No verified supporting evidence was found."
                )

            # Display retrieved chunks
            with st.expander("View retrieved chunks"):

                if retrieved_chunks:

                    for chunk in retrieved_chunks:

                        st.markdown(
                            f"**Chunk {chunk['chunk_id']} "
                            f"| Page {chunk['page']} "
                            f"| Similarity {chunk['score']:.3f}**"
                        )

                        st.write(chunk["text"])

                        st.divider()

                else:

                    st.write(
                        "No chunks passed the retrieval threshold."
                    )

        except Exception as error:

            st.error(f"Error while answering question: {error}")


# ==========================================================
# 15. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Built with Python | Sentence Transformers | FAISS | Groq"
)
