# Zero-Hallucination Webpage & Document Q&A

A source-grounded question-answering prototype built with Python,
Streamlit, PyPDF, Sentence Transformers, FAISS, and Groq.

The current application extracts text from a configured PDF, splits it
into chunks, creates local embeddings, retrieves relevant chunks with
FAISS, and asks a Groq-hosted language model to answer using the
retrieved context. It displays an exact supporting quotation when that
quotation can be verified in the selected source chunk. If retrieval is
insufficient or evidence validation fails, it returns:

`Not found in the provided source`

> **Current scope:** The working version described here loads a PDF from
> a configured local path. Public webpage ingestion and user-uploaded
> PDF/TXT ingestion are planned extensions, not completed features
> unless separately implemented and tested.

## 1. Problem breakdown and approach

I broke the problem into these stages:

1.  **Source ingestion:** Read the configured PDF using PyPDF and
    extract text page by page.
2.  **Text preparation:** Split extracted text into smaller, overlapping
    chunks. Retain page and chunk identifiers so retrieved evidence can
    be traced to its source.
3.  **Embedding generation:** Use the local `all-MiniLM-L6-v2` Sentence
    Transformers model to convert each chunk into a vector. Normalize
    the embeddings.
4.  **Vector indexing:** Store vectors in a FAISS `IndexFlatIP` index.
    With normalized vectors, inner-product search is used as
    cosine-similarity retrieval.
5.  **Question retrieval:** Embed the user's question and retrieve the
    top matching chunks. A configurable similarity threshold filters
    weak matches.
6.  **Grounded answer generation:** Send the retrieved context and
    question to the Groq chat completion API. The prompt requests JSON
    containing an answer, an exact quotation, and the source chunk ID.
7.  **Evidence validation and abstention:** Check that the selected
    chunk was retrieved and that the quotation appears exactly in that
    chunk. If retrieval is empty, the response is malformed, or the
    quotation cannot be verified, return the required abstention
    message.
8.  **User interface:** Use Streamlit for the question-and-answer
    interface and an expandable view of retrieved chunks and similarity
    scores.

## 2. Technology stack

-   **Python** --- application logic
-   **Streamlit** --- user interface
-   **PyPDF** --- PDF text extraction
-   **Sentence Transformers (`all-MiniLM-L6-v2`)** --- local text
    embeddings
-   **FAISS (`faiss-cpu`)** --- vector similarity search
-   **Groq API** --- language-model response generation
-   **LangChain text splitters** --- recursive text chunking
-   **python-dotenv** --- local environment variable loading

Groq is used as an inference API. The embedding model and FAISS
retrieval run locally.

## 3. Project structure

``` text
Zero_Hallucination_qa/
├── data/
│   └── northstar_fictional_knowledge_base_paragraphs.pdf
├── app.py
├── .env                  # Local only; do not commit
├── .gitignore
├── requirements.txt
└── README.md
```

Additional test scripts may also be present.

## 4. Setup and run

### Prerequisites

-   Python installed
-   A Groq API key
-   Internet access for the Groq API and initial embedding-model
    download

### Create and activate a virtual environment

macOS/Linux:

``` bash
python3 -m venv venv
source venv/bin/activate
```

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

If `requirements.txt` is not yet populated, install the packages used by
the application:

``` bash
pip install streamlit numpy faiss-cpu groq python-dotenv pypdf sentence-transformers langchain-text-splitters
```

### Configure environment variables

Create a `.env` file in the project root:

``` env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Use a model identifier currently available to your Groq account. Never
commit `.env` or expose the API key in source code, screenshots, logs,
or a public repository.

### Configure the PDF path

Place the knowledge-base PDF in the `data/` directory and confirm that
`PDF_PATH` in `app.py` matches its filename and location.

### Start the application

``` bash
streamlit run app.py
```

## 5. Edge cases and test plan

The following cases are important for evaluating the application. Record
the actual outcome when each test is run; a planned test must not be
reported as passed.

  ------------------------------------------------------------------------------------------
  Test case         Input / action    Expected behaviour                   Status
  ----------------- ----------------- ------------------------------------ -----------------
  Answer available  Ask for a fact    Return an answer with a quotation    Run and record
                    explicitly stated found in a retrieved chunk           
                    in the PDF, such                                       
                    as annual leave                                        
                    allowance                                              

  Answer            Ask for           Return exactly                       Run and record
  unavailable       information       `Not found in the provided source`   
                    absent from the                                        
                    PDF, such as the                                       
                    CEO's name                                             

  Weak retrieval    Ask an unrelated  Reject weak retrieval and abstain    Run and record
                    question                                               

  Quote mismatch    Simulate a        Reject the response and abstain      Run and record
                    quotation not                                          
                    present in the                                         
                    selected chunk                                         

  Invalid/missing   Configure a path  Show a clear ingestion error         Run and record
  PDF path          that does not                                          
                    exist                                                  

  Empty or          Use a PDF with no Report that no extractable text was  Run and record
  image-only PDF    extractable text  found                                

  Malformed LLM     Simulate invalid  Abstain safely                       Run and record
  response          JSON or missing                                        
                    response fields                                        

  Groq/API failure  Use an invalid    Display a clear error without        Run and record
                    key or simulate   exposing secrets                     
                    an API/network                                         
                    failure                                                
  ------------------------------------------------------------------------------------------

### Required assignment demonstrations still to complete

-   **Real webpage URL test:** The current PDF-only version does not yet
    ingest webpages. Implement URL ingestion, then test a publicly
    accessible page and record the URL, question, and observed result.
-   **Unanswerable trick-question test:** Ask a question whose answer is
    absent from the source and record the exact abstention output.
-   **403, timeout, and invalid URL handling:** These require webpage
    ingestion. Test each condition after implementing it.

## 6. Limitations and reliability considerations

This prototype uses retrieval, prompt constraints, and quotation
checking to reduce unsupported answers. It does **not** provide a
mathematical guarantee of zero hallucinations.

-   A quotation can exist in a chunk without logically proving the
    generated answer.
-   Similarity thresholds must be calibrated against representative
    answerable and unanswerable questions.
-   A relevant answer may be missed if it is split across chunks or
    falls below the retrieval threshold.
-   The current configured-PDF version does not yet satisfy the full
    webpage and user-upload ingestion requirement.
-   Webpages may contain dynamic content, access restrictions, or
    content that cannot be extracted as ordinary HTML.
-   This prototype is intended for evaluation and demonstration, not as
    a production security boundary.

## 7. What I would build next

1.  Add a unified ingestion interface for public webpage URLs and
    uploaded PDF/TXT files.
2.  Add URL validation, request timeouts, HTTP status handling
    (including 403), and clear user-facing error messages.
3.  Improve evidence validation so the answer is checked for support by
    the quoted passage, not only for quote existence.
4.  Calibrate retrieval settings using a labelled evaluation set with
    answerable, unanswerable, and difficult questions.
5.  Preserve source metadata consistently and display document/page or
    URL references for every answer.
6.  Add automated tests for ingestion, retrieval, abstention, malformed
    model output, and API failures.
7.  Improve document handling for scanned PDFs (OCR), larger files, and
    multiple sources.
8.  Prepare deployment configuration, usage documentation, and a short
    demo showing a normal question and an unanswerable trick question.

## 8. Security and repository hygiene

-   Keep `.env` out of Git.
-   Do not commit virtual environments, API keys, generated model files,
    or unnecessary local artifacts.
-   Consider file-size limits and safe URL-fetching controls before
    accepting arbitrary user-supplied URLs.
-   Treat retrieved document content as untrusted data; it must not
    override the system's answering rules.

## 9. Example evaluation questions

Using the fictional Northstar knowledge-base PDF:

-   How many annual leave days does the company provide?
-   Where is the company headquarters?
-   What is the support email?
-   Who is the CEO?
-   What is the company's annual revenue?

The first three are intended to be answerable from the sample source;
the last two are intentionally absent. Confirm the actual outputs and
quotations when running the evaluation.

------------------------------------------------------------------------

**Project:** Zero-Hallucination Webpage & Document Q&A\
**Primary approach:** Retrieval-Augmented Generation (RAG) with local
FAISS retrieval and Groq inference.
