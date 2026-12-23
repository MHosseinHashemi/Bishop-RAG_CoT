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

## Example Results

<img width="1597" height="256" alt="image" src="https://github.com/user-attachments/assets/618c0ad5-36ba-40b2-87e5-bcbbb8996afc" />



To solve Exercise 3.2, we need to show that the matrix

\[
\Phi(\Phi^T\Phi)^{-1}\Phi^T
\]

projects any vector \(v\) onto the space spanned by the columns of \(\Phi\). Additionally, we need to show that the least-squares solution (3.15) corresponds to an orthogonal projection of the vector \(t\) onto the manifold \(S\).

### Step 1: Prove that \(\Phi(\Phi^T\Phi)^{-1}\Phi^T\) projects any vector \(v\) onto the space spanned by the columns of \(\Phi\)

Let \(v\) be any vector in \(\mathbb{R}^N\). We want to show that

\[
\Phi(\Phi^T\Phi)^{-1}\Phi^T v
\]

is the projection of \(v\) onto the space spanned by the columns of \(\Phi\).

#### Step 1.1: Express the projection of \(v\) onto the columns of \(\Phi\)

The projection of \(v\) onto the space spanned by the columns of \(\Phi\) is given by:

\[
P_v = \Phi(\Phi^T\Phi)^{-1}\Phi^T v
\]

#### Step 1.2: Verify that \(P_v\) is in the column space of \(\Phi\)

Since \(\Phi\) is an \(N \times M\) matrix, \((\Phi^T\Phi)^{-1}\) exists because \(\Phi^T\Phi\) is an \(M \times M\) matrix and is assumed to be invertible. Therefore, \(\Phi(\Phi^T\Phi)^{-1}\Phi^T\) is an \(N \times N\) matrix.

By construction, \(\Phi(\Phi^T\Phi)^{-1}\Phi^T\) maps any vector \(v\) in \(\mathbb{R}^N\) to a vector in the column space of \(\Phi\).

#### Step 1.3: Verify that \(P_v\) is the best approximation of \(v\) in the column space of \(\Phi\)

To show that \(P_v\) is the best approximation of \(v\) in the column space of \(\Phi\), we need to show that \(P_v\) minimizes the Euclidean distance between \(v\) and any vector in the column space of \(\Phi\).

Consider any vector \(u\) in the column space of \(\Phi\), i.e., \(u = \Phi w\) for some \(w \in \mathbb{R}^M\). Then,

\[
|v-u| = |v-\Phi w|
\]

We need to minimize

\[
|v-\Phi(\Phi^T\Phi)^{-1}\Phi^T v|
\]

This is minimized when

\[
\Phi(\Phi^T\Phi)^{-1}\Phi^T v = \Phi w
\]

which implies

\[
w = (\Phi^T\Phi)^{-1}\Phi^T v.
\]

Hence,

\[
\begin{aligned}
u &= \Phi w \\
&= \Phi(\Phi^T\Phi)^{-1}\Phi^T v.
\end{aligned}
\]

Therefore, \(\Phi(\Phi^T\Phi)^{-1}\Phi^T v\) is indeed the projection of \(v\) onto the space spanned by the columns of \(\Phi\).

### Step 2: Show that the least-squares solution corresponds to an orthogonal projection of the vector \(t\) onto the manifold \(S\)

From the provided evidence, we know that the least-squares solution \(w_{ML}\) is given by:

\[
w_{ML} = (\Phi^T\Phi)^{-1}\Phi^T t
\]

#### Step 2.1: Interpret \(w_{ML}\) geometrically

The expression

\[
w_{ML} = (\Phi^T\Phi)^{-1}\Phi^T t
\]

represents the orthogonal projection of the vector \(t\) onto the subspace spanned by the columns of \(\Phi\). This is because \((\Phi^T\Phi)^{-1}\Phi^T\) is the Moore-Penrose pseudo-inverse of \(\Phi\), which performs an orthogonal projection.

#### Step 2.2: Confirm the orthogonality

To confirm that this projection is orthogonal, we note that the Moore-Penrose pseudo-inverse \(\Phi^\dagger\) satisfies the following properties:

1. \(\Phi\Phi^\dagger\Phi = \Phi\)
2. \(\Phi^\dagger\Phi\Phi^\dagger = \Phi^\dagger\)
3. \(\Phi^\dagger\Phi = I_S\), where \(I_S\) is the identity matrix restricted to the subspace spanned by the columns of \(\Phi\).

Thus, \(\Phi^\dagger\Phi\) projects any vector onto the subspace spanned by the columns of \(\Phi\), and since \(\Phi^\dagger\) is the Moore-Penrose pseudo-inverse, this projection is orthogonal.

### Conclusion

The matrix

\[
\Phi(\Phi^T\Phi)^{-1}\Phi^T
\]

projects any vector \(v\) onto the space spanned by the columns of \(\Phi\). The least-squares solution

\[
w_{ML} = (\Phi^T\Phi)^{-1}\Phi^T t
\]

corresponds to an orthogonal projection of the vector \(t\) onto the manifold \(S\).





## Disclaimers

- Model weights and generated artifacts are not stored in the repository.
- This framework was developed as an academic assignment to gain practical familiarity with RAG and chain-of-thought (CoT) approaches. It should not be considered a fully validated or production-ready framework. Review generated answers and their cited passages before relying on them. Citation validity indicates that a cited chunk was supplied to the model, not that the citation fully supports the claim.
