"""Document conversion, inspection, question extraction, and chunking:
This module contains the data-preparation steps used by the Demo notebook. 
It deliberately does not load embedding or language models.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote
from typing import Any


# ---------------------------------------------------------------------------
# PDF conversion with Docling
# ---------------------------------------------------------------------------

def convert_pdf(pdf_path: str | Path, output_dir: str | Path) -> Path:
    """Convert one PDF to Markdown with referenced images using Docling:

    Returns the path to the generated Markdown file. The function expects
    Docling to produce a Markdown file with the same stem as the PDF.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "docling",
        "convert",
        str(pdf_path),
        "--to",
        "md",
        "--pipeline",
        "vlm",
        "--vlm-model",
        "granite_docling",
        "--image-export-mode",
        "referenced",
        "--output",
        str(output_dir),
    ]

    subprocess.run(command, check=True)

    markdown_path = output_dir / f"{pdf_path.stem}.md"
    if not markdown_path.is_file():
        # Docling output naming can vary by version; accept one unambiguous
        # Markdown file rather than silently choosing among several files
        markdown_files = sorted(output_dir.glob("*.md"))
        if len(markdown_files) == 1:
            markdown_path = markdown_files[0]
        else:
            raise FileNotFoundError(
                f"Could not identify Markdown output for {pdf_path.name}. "
                f"Expected {markdown_path.name}; found: "
                f"{[path.name for path in markdown_files]}"
            )

    return markdown_path


def convert_source_documents(config: Any) -> tuple[Path, Path]:
    """Convert the chapter and exercise PDFs specified by ``Config``"""
    config.create_output_dirs()
    chapter_md = convert_pdf(config.CHAPTER_PDF, config.CHAPTER_OUTPUT_DIR)
    questions_md = convert_pdf(config.QUESTIONS_PDF, config.QUESTIONS_OUTPUT_DIR)
    return chapter_md, questions_md


# ---------------------------------------------------------------------------
# Markdown and image inspection
# ---------------------------------------------------------------------------

def read_markdown(markdown_path: str | Path) -> str:
    """Read a non-empty UTF-8 Markdown file."""
    markdown_path = Path(markdown_path)
    if not markdown_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {markdown_path}")

    content = markdown_path.read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError(f"Markdown file is empty: {markdown_path}")
    return content


def inspect_markdown_images(
    markdown_path: str | Path,
) -> tuple[list[Path], list[str]]:
    """Return existing local image paths and unresolved image references"""
    markdown_path = Path(markdown_path)
    content = read_markdown(markdown_path)

    image_refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", content)
    found: list[Path] = []
    missing: list[str] = []

    for ref in image_refs:
        ref = ref.strip()
        if ref.startswith(("http://", "https://", "data:")):
            continue

        # Decode URL-escaped characters in filenames (spaces, parentheses, etc.).
        decoded_ref = unquote(ref)
        image_path = (markdown_path.parent / decoded_ref).resolve()

        if image_path.is_file():
            found.append(image_path)
        else:
            missing.append(ref)

    return found, missing


# ---------------------------------------------------------------------------
# Chapter chunking
# ---------------------------------------------------------------------------

def count_tokens(text: str, tokenizer: Any) -> int:
    """Count tokens with the tokenizer supplied by the embedding model."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_markdown(
    markdown_text: str,
    tokenizer: Any,
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """Split Markdown into heading-aware token windows:

    Each chunk retains its section heading as a text prefix, matching the
    notebook's original chunk representation and downstream retrieval format
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap >= 0")

    lines = markdown_text.splitlines()
    sections: list[tuple[str, str]] = []
    current_heading = "Document"
    current_content: list[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if heading_match:
            if current_content:
                sections.append(
                    (current_heading, "\n".join(current_content).strip())
                )
            current_heading = heading_match.group(2).strip()
            current_content = []
        else:
            current_content.append(line)

    if current_content:
        sections.append((current_heading, "\n".join(current_content).strip()))

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap

    for heading, content in sections:
        if not content:
            continue

        token_ids = tokenizer.encode(content, add_special_tokens=False)
        if not token_ids:
            continue

        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + chunk_size]
            if not window:
                continue

            text = tokenizer.decode(
                window,
                skip_special_tokens=True,
            ).strip()
            if not text:
                continue

            stored_text = f"Section: {heading}\n\n{text}"
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "section": heading,
                    "text": stored_text,
                    "token_count": count_tokens(stored_text, tokenizer),
                }
            )

            if start + chunk_size >= len(token_ids):
                break

    if not chunks:
        raise ValueError("Chunking produced no usable chunks.")

    return chunks


# ---------------------------------------------------------------------------
# Exercise extraction and validation
# ---------------------------------------------------------------------------

def parse_questions(markdown_text: str) -> list[dict[str, str]]:
    """Extract Chapter 3 exercise numbers and their Markdown text:

    Supports both heading-style entries (for example ``## 3.2``) and list
    entries (for example ``- 3.3``) found in the converted exercise document
    """
    markdown_text = markdown_text.replace("\r\n", "\n")

    pattern = re.compile(
        r"(?m)^[ \t]*(?:#{1,6}[ \t]*|[-*+][ \t]+)?"
        r"(3\.\d+)"
        r"[ \t]*(?:\([^)]*\))?"
        r"[ \t.:)\-–—]*"
    )

    matches = list(pattern.finditer(markdown_text))
    questions: list[dict[str, str]] = []

    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown_text)
        question_text = markdown_text[start:end].strip()

        # Remove repeated chapter title lines that Docling may insert mid-entry
        question_text = re.sub(
            r"(?m)^#{1,6}[ \t]*3\.[ \t]+LINEAR MODELS FOR REGRESSION[ \t]*$",
            "",
            question_text,
            flags=re.IGNORECASE,
        )
        question_text = re.sub(r"\s+", " ", question_text).strip()

        if question_text:
            questions.append({"number": match.group(1), "text": question_text})

    return questions


def validate_questions(
    questions: list[dict[str, str]],
    expected_numbers: list[str] | None = None,
) -> None:
    """Raise a clear error if exercise numbers are missing or duplicated"""
    if expected_numbers is None:
        expected_numbers = [f"3.{number}" for number in range(2, 25)]

    found_numbers = [question["number"] for question in questions]
    missing = sorted(set(expected_numbers) - set(found_numbers))
    unexpected = sorted(set(found_numbers) - set(expected_numbers))
    duplicates = sorted(
        number for number in set(found_numbers)
        if found_numbers.count(number) > 1
    )

    if missing or unexpected or duplicates:
        raise ValueError(
            "Question validation failed.\n"
            f"Missing: {missing}\n"
            f"Unexpected: {unexpected}\n"
            f"Duplicates: {duplicates}"
        )


# ---------------------------------------------------------------------------
# One-call preparation helper for the notebook
# ---------------------------------------------------------------------------

def prepare_documents(
    config: Any,
    tokenizer: Any,
    convert_pdfs: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Load Markdown, create chapter chunks, and extract validated questions:

    Remmebr to set ``convert_pdfs=True`` to run Docling first. Otherwise, the Markdown
    files must already exist in the configured output directories
    """
    if convert_pdfs:
        chapter_md_path, questions_md_path = convert_source_documents(config)
    else:
        chapter_md_path = Path(config.CHAPTER_MD_PATH)
        questions_md_path = Path(config.QUESTIONS_MD_PATH)

    chapter_markdown = read_markdown(chapter_md_path)
    questions_markdown = read_markdown(questions_md_path)

    chunks = chunk_markdown(
        chapter_markdown,
        tokenizer=tokenizer,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
    )

    questions = parse_questions(questions_markdown)
    validate_questions(questions)

    return chunks, questions
