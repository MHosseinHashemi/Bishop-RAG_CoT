# Bishop Chapter 3 RAG+CoT

A retrieval-augmented generation (RAG) system for answering exercises from Chapter 3, **“Linear Models for Regression,”** of Christopher M. Bishop’s *Pattern Recognition and Machine Learning*, delivered as an assignment for the *Learning to Reason with LLMs* course at IASBS.

The project combines dense and lexical retrieval to find relevant chapter passages, reranks the retrieved evidence, and uses an instruction-tuned language model to generate answers with chunk-level citations.

## Framework overview

The framework has two inputs: the chapter PDF, which provides the knowledge base, and the exercise PDF, which provides the questions. For each question, the system retrieves and reranks relevant chapter chunks before generating a cited answer.

```mermaid
flowchart TD
    A[Chapter PDF] --> B[Docling conversion]
    B --> C[Text extraction and chunking]
    C --> D[BGE-M3 embeddings]
    C --> E[BM25 index]
    D --> F[FAISS dense index]

    G[Questions PDF] --> H[Question extraction]
    H --> I[Exercise question]

    F --> J[Dense retrieval]
    E --> K[BM25 retrieval]
    I --> J
    I --> K

    J --> L[Reciprocal Rank Fusion]
    K --> L
    L --> M[BGE Reranker]
    M --> N[Top relevant chunks]

    I --> O[Qwen2.5-3B-Instruct]
    N --> O
    O --> P[Answer with chunk citations]
    P --> Q[Citation validation]
    Q --> R[JSON results]
```

## Pipeline

1. **Document processing:** Convert and process the chapter and exercise PDFs with Docling.
2. **Chunking:** Split the chapter text into token-aware chunks.
3. **Hybrid retrieval:** Combine BGE-M3 dense retrieval (FAISS) with BM25 lexical retrieval using reciprocal rank fusion.
4. **Reranking:** Reorder candidate passages with BGE Reranker.
5. **Generation:** Use Qwen2.5-3B-Instruct to answer each exercise from the retrieved passages.
6. **Citation validation:** Check that cited chunk IDs belong to the evidence supplied to the model.

## Project structure

```text
.
├── config.py
├── data_processing.py
├── retrieval.py
├── rag_pipeline.py
├── main.py
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── demo.ipynb
├── data/
└── outputs/
```

- `config.py` — paths, model names, and pipeline parameters.
- `data_processing.py` — PDF conversion, document preparation, question extraction, and chunking.
- `retrieval.py` — embedding, FAISS, BM25, rank fusion, and reranking.
- `rag_pipeline.py` — prompt construction, answer generation, citation validation, and result saving.
- `main.py` — command-line entry point for running the complete pipeline.
- `notebooks/demo.ipynb` — notebook-based demonstration of the workflow.

## Requirements

- Python 3.10 or later is recommended.
- Install the Python dependencies:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\\Scripts\\activate

pip install -r requirements.txt
```

PyTorch is installed through `requirements.txt`. For GPU execution, install a PyTorch build compatible with your CUDA environment if the default installation is not suitable.

The first run may download the configured language, embedding, and reranking models from Hugging Face. A CUDA-capable GPU is recommended for practical generation speed; CPU execution may be considerably slower.

## Input documents

Place the two source PDFs in the locations specified in `config.py`:

- `Chapter 3-No Questions.pdf` — chapter material used as the knowledge source.
- `Questions.pdf` — exercises to be answered.

The default run uses the prepared document files if they already exist. To run Docling conversion again, pass `--convert-pdfs`.

## Run

Run commands from the repository root.

```bash
# Run the configured number of questions
python main.py

# Run a specified number of questions
python main.py --limit 5

# Run all extracted questions
python main.py --all

# Re-run PDF conversion before processing
python main.py --convert-pdfs

# Choose a different results file
python main.py --limit 5 --output outputs/sample_results.json
```

The default number of questions is controlled by `RUN_LIMIT` in `config.py`.

## Results

Results are saved as JSON under `outputs/` (by default, `outputs/results.json`, unless changed in `config.py`). The file contains each question, its generated answer, retrieved and included chunk IDs, and a citation-validation report.

Citation validation checks whether cited chunk IDs were included in the context passed to the generator. It does not independently verify the mathematical correctness or completeness of an answer.

## Disclaimers

- Model weights and generated artifacts are not stored in the repository.
- This framework was developed as an academic assignment to gain practical familiarity with RAG and chain-of-thought (CoT) approaches. It should not be considered a fully validated or production-ready framework. Review generated answers and their cited passages before relying on them. Citation validity indicates that a cited chunk was supplied to the model, not that the citation fully supports the claim.
