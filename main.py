"""Command-line entry point for the Chapter 3 RAG project.

Run from the repository root:
    python main.py

The demo notebook can remain a separate, presentation-focused artifact. This
script is the reproducible entry point for running the pipeline end to end.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import Config
from data_processing import prepare_documents
from rag_pipeline import RAGPipeline
from retrieval import HybridRetriever


logger = logging.getLogger("bishop_chapter3_rag")


def get_setting(config: Any, *names: str, default: Any = None) -> Any:
    """Return the first available non-None setting from the config."""
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def load_models(config: Any):
    """Load the generator, embedding model, and reranker."""
    generator_name = get_setting(
        config, "GENERATOR_MODEL", "GENERATION_MODEL",
        default="Qwen/Qwen2.5-3B-Instruct",
    )
    embedding_name = get_setting(
        config, "EMBEDDING_MODEL", "EMBEDDER_MODEL",
        default="BAAI/bge-m3",
    )
    reranker_name = get_setting(
        config, "RERANKER_MODEL",
        default="BAAI/bge-reranker-v2-m3",
    )

    logger.info("Loading generator tokenizer: %s", generator_name)
    tokenizer = AutoTokenizer.from_pretrained(generator_name)

    logger.info("Loading generator model: %s", generator_name)
    model_kwargs = {"device_map": "auto"}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(generator_name, **model_kwargs)

    logger.info("Loading embedding model: %s", embedding_name)
    embedder = SentenceTransformer(embedding_name)

    logger.info("Loading reranker: %s", reranker_name)
    reranker = CrossEncoder(
        reranker_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    return tokenizer, model, embedder, reranker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Chapter 3 hybrid RAG pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of questions to run. Omit to use Config.RUN_LIMIT; use "
             "--all to run every parsed question.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all parsed questions, overriding Config.RUN_LIMIT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path. Defaults to Config.RESULTS_PATH.",
    )
    parser.add_argument(
        "--convert-pdfs",
        action="store_true",
        help="Run Docling conversion before preparing documents.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer.")

    config = Config()

    # The generator tokenizer is also used for consistent token-based chunking.
    tokenizer, model, embedder, reranker = load_models(config)

    logger.info("Preparing chapter chunks and exercise questions")
    chunks, questions = prepare_documents(
        config=config,
        tokenizer=tokenizer,
        convert_pdfs=args.convert_pdfs,
    )
    if not chunks:
        raise RuntimeError("Document preparation returned no chunks.")
    if not questions:
        raise RuntimeError("Document preparation returned no questions.")

    logger.info("Prepared %d chunks and %d questions", len(chunks), len(questions))

    logger.info("Building hybrid retriever")
    retriever = HybridRetriever(
        config=config,
        chunks=chunks,
        embedder=embedder,
        reranker=reranker,
    )

    pipeline = RAGPipeline(
        config=config,
        retriever=retriever,
        tokenizer=tokenizer,
        model=model,
    )

    if args.all:
        # RAGPipeline.run(None) falls back to Config.RUN_LIMIT, so pass the
        # explicit question count to guarantee that every question is selected.
        run_limit = len(questions)
    elif args.limit is not None:
        run_limit = args.limit
    else:
        run_limit = get_setting(config, "RUN_LIMIT", "run_limit", default=3)

    output_path = str(args.output) if args.output else None
    logger.info(
        "Starting run (%s questions)",
        "all" if run_limit is None else run_limit,
    )
    results = pipeline.run(
        questions=questions,
        run_limit=run_limit,
        output_path=output_path,
        save_after_each=True,
    )

    saved_path = pipeline.save_results(results, output_path=output_path)
    valid = sum(
        1 for result in results
        if result.get("citations", {}).get("citation_valid", False)
    )
    logger.info("Completed %d questions", len(results))
    logger.info("Citation validation passed for %d/%d answers", valid, len(results))
    logger.info("Results saved to %s", saved_path.resolve())


if __name__ == "__main__":
    main()
