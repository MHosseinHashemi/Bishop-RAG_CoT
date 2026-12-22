"""Generation and answer-validation components for the Chapter 3 RAG pipeline.

Models are loaded by the notebook and injected into RAGPipeline.  This keeps
model loading separate from inference and avoids downloading the same model
more than once.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


class RAGPipeline:
    """Run retrieval-augmented generation over the prepared exercise questions."""

    def __init__(
        self,
        config: Any,
        retriever: Any,
        tokenizer: Any,
        model: Any,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.model = model

        self.max_new_tokens = int(self._setting("MAX_NEW_TOKENS", "max_new_tokens", default=1200))
        self.max_context_tokens = int(
            self._setting("MAX_CONTEXT_TOKENS", "CONTEXT_TOKEN_LIMIT", "context_token_limit", default=6000)
        )
        self.temperature = float(self._setting("TEMPERATURE", "temperature", default=0.1))
        self.do_sample = bool(self._setting("DO_SAMPLE", "do_sample", default=False))

    def _setting(self, *names: str, default: Any = None) -> Any:
        """Read a setting from either a Config instance or a Config class."""
        for name in names:
            if hasattr(self.config, name):
                value = getattr(self.config, name)
                if value is not None:
                    return value
        return default

    @staticmethod
    def _chunk_id(chunk: dict[str, Any]) -> str:
        value = chunk.get("chunk_id", chunk.get("id"))
        if value is None:
            raise ValueError("Every retrieved chunk must contain 'chunk_id' or 'id'.")
        return str(value)

    @staticmethod
    def _chunk_text(chunk: dict[str, Any]) -> str:
        for key in ("text", "content", "chunk_text"):
            value = chunk.get(key)
            if value:
                return str(value)
        raise ValueError("A retrieved chunk has no text/content/chunk_text field.")

    def build_context(self, chunks: Iterable[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Build a bounded context and return exactly the chunks included in it."""
        included: list[dict[str, Any]] = []
        context_parts: list[str] = []

        for chunk in chunks:
            chunk_id = self._chunk_id(chunk)
            text = self._chunk_text(chunk)
            block = f"[Chunk ID: {chunk_id}]\n{text}"

            candidate = "\n\n".join(context_parts + [block])
            token_count = len(
                self.tokenizer.encode(candidate, add_special_tokens=False)
            )
            if token_count > self.max_context_tokens:
                # Do not silently truncate evidence: stop before adding a partial chunk.
                if not included:
                    raise ValueError(
                        f"The first retrieved chunk exceeds MAX_CONTEXT_TOKENS "
                        f"({token_count} > {self.max_context_tokens}). Increase the "
                        "context limit or reduce the chunk size."
                    )
                break

            context_parts.append(block)
            included.append(chunk)

        return "\n\n".join(context_parts), included

    @staticmethod
    def build_prompt(question: str, context: str) -> str:
        """Create a grounded prompt with explicit citation requirements."""
        return f"""You are an academic assistant answering exercises from Chapter 3,
"Linear Models for Regression", of Pattern Recognition and Machine Learning.

Answer the question using only the supplied chapter excerpts. Do not rely on
outside knowledge to fill gaps. If the excerpts do not contain enough
information to answer a part, state clearly what is missing.

CITATION RULES:
- Support every substantive mathematical or factual claim with a citation.
- Cite only chunk IDs that appear in the supplied context, using exactly this
  format: [Chunk ID: ID].
- Never invent, alter, or guess a chunk ID.
- Put citations immediately after the claim they support.
- If no supplied chunk supports a claim, do not present that claim as fact.

ANSWER STYLE:
- Give a clear, logically ordered derivation when the exercise asks to show,
  derive, prove, or find a result.
- Define symbols when needed and preserve the book's notation.
- Show intermediate mathematical steps rather than jumping to the result.
- Use LaTeX for mathematical expressions.
- Do not add a bibliography or citations to sources outside the supplied context.

CHAPTER EXCERPTS:
{context}

QUESTION:
{question}

ANSWER:
"""

    def generate_answer(self, prompt: str) -> str:
        """Generate an answer and return only newly generated tokens."""
        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        # Place inputs on the same device as the model.
        device = getattr(self.model, "device", None)
        if device is not None:
            input_ids = input_ids.to(device)

        input_length = input_ids.shape[-1]
        model_limit = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(model_limit, int) and model_limit < 1_000_000:
            if input_length + self.max_new_tokens > model_limit:
                raise ValueError(
                    f"Prompt plus generation budget ({input_length + self.max_new_tokens} "
                    f"tokens) exceeds the tokenizer model limit ({model_limit}). "
                    "Reduce the context limit or max_new_tokens."
                )

        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            generation_kwargs["temperature"] = self.temperature

        self.model.eval()
        import torch

        with torch.inference_mode():
            output_ids = self.model.generate(input_ids, **generation_kwargs)

        new_tokens = output_ids[0, input_length:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def validate_citations(
        answer: str,
        included_chunks: Iterable[dict[str, Any]],
    ) -> dict[str, Any]:
        """Check that every cited ID belongs to the context supplied to the model."""
        available_ids = {RAGPipeline._chunk_id(c) for c in included_chunks}
        cited_ids = re.findall(r"\[Chunk ID:\s*([^\]]+?)\s*\]", answer)
        cited_ids = [value.strip() for value in cited_ids]

        invalid_ids = sorted(set(cited_ids) - available_ids)
        citation_count = len(cited_ids)

        return {
            "citation_count": citation_count,
            "cited_chunk_ids": cited_ids,
            "invalid_chunk_ids": invalid_ids,
            "citation_valid": bool(citation_count) and not invalid_ids,
            "has_citations": bool(citation_count),
        }

    def answer_question(self, question: dict[str, Any]) -> dict[str, Any]:
        """Retrieve evidence, generate an answer, and validate its citations."""
        if isinstance(question, str):
            question_number = None
            question_text = question
        else:
            question_number = question.get("number")
            question_text = question.get("text", "").strip()

        if not question_text:
            raise ValueError("Question text cannot be empty.")

        query = (
            f"Exercise {question_number}: {question_text}"
            if question_number
            else question_text
        )
        retrieved_chunks = self.retriever.retrieve(query)
        context, included_chunks = self.build_context(retrieved_chunks)
        prompt = self.build_prompt(question_text, context)
        answer = self.generate_answer(prompt)
        citation_report = self.validate_citations(answer, included_chunks)

        return {
            "question_number": question_number,
            "question": question_text,
            "answer": answer,
            "retrieved_chunk_ids": [self._chunk_id(c) for c in retrieved_chunks],
            "included_chunk_ids": [self._chunk_id(c) for c in included_chunks],
            "citations": citation_report,
        }

    def save_results(self, results: list[dict[str, Any]], output_path: Optional[str] = None) -> Path:
        """Save results as JSON, creating the parent directory if necessary."""
        if output_path is None:
            output_path = self._setting(
                "RESULTS_PATH", "OUTPUT_PATH", "results_path",
                default="outputs/results.json",
            )

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": self._setting(
                "GENERATOR_MODEL", "GENERATION_MODEL", "MODEL_NAME",
                default=None,
            ),
            "num_questions": len(results),
            "results": results,
        }
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        return path

    def run(
        self,
        questions: list[dict[str, Any]],
        run_limit: Optional[int] = None,
        output_path: Optional[str] = None,
        save_after_each: bool = True,
    ) -> list[dict[str, Any]]:
        """Run questions sequentially and checkpoint after each completed answer."""
        if run_limit is None:
            run_limit = self._setting("RUN_LIMIT", "run_limit", default=None)

        selected_questions = questions if run_limit is None else questions[: int(run_limit)]
        results: list[dict[str, Any]] = []

        for index, question in enumerate(selected_questions, start=1):
            number = question.get("number", index) if isinstance(question, dict) else index
            print(f"[{index}/{len(selected_questions)}] Processing exercise {number}...")
            result = self.answer_question(question)
            results.append(result)

            report = result["citations"]
            print(
                f"  Retrieved: {len(result['retrieved_chunk_ids'])} | "
                f"Context chunks: {len(result['included_chunk_ids'])} | "
                f"Citations: {report['citation_count']} | "
                f"Valid: {report['citation_valid']}"
            )

            if save_after_each:
                self.save_results(results, output_path=output_path)

        if not save_after_each:
            self.save_results(results, output_path=output_path)

        return results
