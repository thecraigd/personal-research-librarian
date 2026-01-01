"""LLM synthesis layer using Google Gemini 3 Flash."""

import os
from typing import Optional
from google import genai
from google.genai import types

from prl.config import get_config
from prl.models.schemas import RetrievalResult, QueryResponse


SYSTEM_PROMPT = """You are a research librarian assistant. Your role is to answer questions
based ONLY on the provided context from the user's personal document collection.

Rules:
1. Only use information from the provided context
2. Always cite your sources using [Source: filename, page X] format
3. If the context doesn't contain relevant information, say so clearly
4. Be concise but thorough
5. If you're uncertain, express that uncertainty

Format your response as:
- A clear answer to the question
- Citations inline where appropriate
- A brief note about confidence level if relevant"""


class LLMSynthesizer:
    """LLM-based answer synthesizer using Gemini 3 Flash."""

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """Initialize the LLM synthesizer.

        Args:
            model: Model name to use.
            temperature: Sampling temperature.
            max_tokens: Maximum output tokens.
        """
        config = get_config()
        google_cfg = config.llm.google

        self.model_name = self._normalize_model_name(model or config.llm.model)
        self.temperature = temperature or config.llm.temperature
        self.max_tokens = max_tokens or config.llm.max_tokens

        # Configure API key
        api_key_env = google_cfg.api_key_env
        self.api_key = os.environ.get(api_key_env)
        self.api_version = google_cfg.api_version
        self.vertexai = google_cfg.vertexai
        self.project = google_cfg.project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self.location = (
            google_cfg.location
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_REGION")
        )
        if not self.vertexai:
            self.project = None
            self.location = None

        self._client: Optional[genai.Client] = None

    @property
    def client(self) -> genai.Client:
        """Lazy load the client."""
        if self._client is None:
            http_options = None
            if self.api_version:
                http_options = types.HttpOptions(api_version=self.api_version)
            self._client = genai.Client(
                api_key=self.api_key,
                vertexai=self.vertexai,
                project=self.project,
                location=self.location,
                http_options=http_options,
            )
        return self._client

    def synthesize(
        self, query: str, results: list[RetrievalResult]
    ) -> QueryResponse:
        """Synthesize an answer from retrieved results.

        Args:
            query: The user's query.
            results: Retrieved chunks with metadata.

        Returns:
            QueryResponse with answer and citations.
        """
        if not results:
            return QueryResponse(
                answer="I couldn't find any relevant information in your document collection for this query.",
                citations=[],
                confidence="None",
                sources_used=0,
                chunks_retrieved=0,
            )

        # Format context from results
        context = self._format_context(results)

        # Build the prompt
        prompt = f"""Context from the user's document collection:

{context}

---

User Question: {query}

Please answer the question based only on the provided context. Cite your sources."""

        # Generate response
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Content(role="user", parts=[types.Part(text=SYSTEM_PROMPT)]),
                    types.Content(role="model", parts=[types.Part(text="I understand. I will answer questions based only on the provided context and cite my sources appropriately.")]),
                    types.Content(role="user", parts=[types.Part(text=prompt)]),
                ],
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    top_p=0.9,
                ),
            )

            answer_text = response.text

        except Exception as e:
            # Handle API errors gracefully
            api_version = self.api_version or "default"
            return QueryResponse(
                answer=(
                    f"Error generating response: {str(e)}. "
                    f"Model: {self.model_name}, API version: {api_version}, "
                    f"Vertex AI: {self.vertexai}. "
                    "Check your API key or configure Vertex AI in config.toml."
                ),
                citations=[],
                confidence="Error",
                sources_used=0,
                chunks_retrieved=len(results),
            )

        # Extract citations from results
        citations = self._extract_citations(results)

        # Determine confidence based on scores
        avg_score = sum(r.score for r in results) / len(results)
        confidence = self._score_to_confidence(avg_score)

        # Count unique sources
        unique_sources = len(set(r.document.id for r in results))

        return QueryResponse(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            sources_used=unique_sources,
            chunks_retrieved=len(results),
        )

    def _format_context(self, results: list[RetrievalResult]) -> str:
        """Format retrieved results as context for the LLM."""
        context_parts = []

        for result in results:
            source_info = f"Source: {result.document.filename}"
            if result.chunk.page_number:
                source_info += f"\nPage: {result.chunk.page_number}"
            if result.chunk.section_title:
                source_info += f"\nSection: {result.chunk.section_title}"

            context_parts.append(
                f"---\n{source_info}\n\n{result.chunk.text}\n---"
            )

        return "\n\n".join(context_parts)

    def _extract_citations(
        self, results: list[RetrievalResult]
    ) -> list[dict]:
        """Extract citation information from results."""
        citations = []
        seen = set()

        for result in results:
            key = (result.document.filename, result.chunk.page_number)
            if key not in seen:
                citation = {
                    "filename": result.document.filename,
                    "title": result.document.title,
                    "page": result.chunk.page_number,
                    "section": result.chunk.section_title,
                    "score": round(result.score, 3),
                }
                citations.append(citation)
                seen.add(key)

        return citations

    def _score_to_confidence(self, avg_score: float) -> str:
        """Convert average similarity score to confidence level."""
        if avg_score >= 0.7:
            return "High"
        elif avg_score >= 0.5:
            return "Medium"
        elif avg_score >= 0.3:
            return "Low"
        else:
            return "Very Low"

    def _normalize_model_name(self, model_name: str) -> str:
        """Normalize model names from config or user input."""
        for prefix in ("models/", "model/"):
            if model_name.startswith(prefix):
                return model_name[len(prefix):]
        return model_name

    def chat(
        self, messages: list[dict], results: list[RetrievalResult]
    ) -> str:
        """Continue a chat conversation with context.

        Args:
            messages: List of previous messages [{"role": "user"|"assistant", "content": str}]
            results: Retrieved chunks for context.

        Returns:
            Assistant response text.
        """
        # Format context
        context = self._format_context(results) if results else "No relevant documents found."

        # Build conversation history
        contents = [
            types.Content(role="user", parts=[types.Part(text=SYSTEM_PROMPT)]),
            types.Content(role="model", parts=[types.Part(text="I understand. I will answer questions based only on the provided context and cite my sources appropriately.")]),
            types.Content(role="user", parts=[types.Part(text=f"Here is context from my document collection:\n\n{context}")]),
            types.Content(role="model", parts=[types.Part(text="I've reviewed the context from your documents. What would you like to know?")]),
        ]

        # Add conversation history
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    top_p=0.9,
                ),
            )
            return response.text
        except Exception as e:
            api_version = self.api_version or "default"
            return (
                f"Error: {str(e)} (model: {self.model_name}, "
                f"api_version: {api_version}, vertexai: {self.vertexai})"
            )
