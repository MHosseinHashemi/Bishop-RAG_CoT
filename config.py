"""Configuration for the Bishop Chapter 3 RAG project.
Make sure to edit the paths below
"""

import os
from pathlib import Path


class Config:
    # ------------------------------------------------------------------
    # Project paths
    # ------------------------------------------------------------------
    # Kaggle input directory containing the two original PDFs.
    PDF_DIR = Path(
        os.getenv(
            "BISHOP_PDF_DIR",
            "/kaggle/input/datasets/mohammadhossein77/bishop-chapter-3",
        )
    )

    CHAPTER_PDF = PDF_DIR / "Chapter 3-No Questions.pdf"
    QUESTIONS_PDF = PDF_DIR / "Questions.pdf"

    # Docling Markdown and referenced-image output directories
    WORK_DIR = Path(os.getenv("BISHOP_WORK_DIR", "/kaggle/working"))
    CHAPTER_OUTPUT_DIR = WORK_DIR / "docling_chapter"
    QUESTIONS_OUTPUT_DIR = WORK_DIR / "docling_questions"

    # Expected Markdown files produced by Docling
    CHAPTER_MD_PATH = CHAPTER_OUTPUT_DIR / "Chapter 3-No Questions.md"
    QUESTIONS_MD_PATH = QUESTIONS_OUTPUT_DIR / "Questions.md"

    # Generated answers and resumable checkpoint
    OUTPUT_FILE = WORK_DIR / "bishop_chapter3_solutions.json"
    CHECKPOINT_FILE = WORK_DIR / "bishop_chapter3_checkpoint.json"

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
    RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------
    SEED = 42

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    CHUNK_SIZE = 700
    CHUNK_OVERLAP = 100

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    DENSE_TOP_K = 8
    BM25_TOP_K = 8
    FINAL_TOP_K = 5

    # ------------------------------------------------------------------
    # Context and generation
    # ------------------------------------------------------------------
    MAX_CONTEXT_TOKENS = 6000
    MAX_NEW_TOKENS = 1200
    TEMPERATURE = 0.0
    DO_SAMPLE = False

    # Batch sizes
    EMBEDDING_BATCH_SIZE = 16
    RERANKER_BATCH_SIZE = 8

    # Set to 3 for a quick presentation run, or None to process all questions
    RUN_LIMIT = 3

    # Difficulty labels used in the results table
    DIFFICULTY = {
        "3.2": "Medium",
        "3.3": "Easy",
        "3.4": "Easy",
        "3.5": "Easy",
        "3.6": "Easy",
        "3.7": "Easy",
        "3.8": "Medium",
        "3.9": "Medium",
        "3.10": "Medium",
        "3.11": "Medium",
        "3.12": "Medium",
        "3.13": "Medium",
        "3.14": "Medium",
        "3.15": "Medium",
        "3.16": "Medium",
        "3.17": "Medium",
        "3.18": "Medium",
        "3.19": "Medium",
        "3.20": "Medium",
        "3.21": "Medium",
        "3.22": "Medium",
        "3.23": "Medium",
        "3.24": "Medium",
    }

    @classmethod
    def create_output_dirs(cls):
        """Create the working and Docling output directories if needed"""
        cls.WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.CHAPTER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.QUESTIONS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
