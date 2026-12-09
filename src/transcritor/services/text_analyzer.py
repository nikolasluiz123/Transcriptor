import json
import os
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from transcritor.models.domain import AllowedLLMModel, TranscriptChunk
from transcritor.models.llm_schemas import ChunkAnalysisResult, FinalOrganizedNotes
from transcritor.services.timeline_merger import format_timestamp

TModel = TypeVar("TModel", bound=BaseModel)


class OllamaTextAnalyzer:
    """Executa limpeza por chunk (Map) e consolidacao tematica (Reduce) via Ollama."""

    def __init__(
        self,
        chunk_cleaner_model: AllowedLLMModel = "gemma4:12b",
        topic_organizer_model: AllowedLLMModel = "gemma4:26b",
        ollama_host: str = "http://localhost:11434",
        num_ctx: int = 16384,
        temperature: float = 0.1,
        client: Any | None = None,
    ) -> None:
        self._chunk_cleaner_model: AllowedLLMModel = chunk_cleaner_model
        self._topic_organizer_model: AllowedLLMModel = topic_organizer_model
        self._ollama_host = ollama_host
        self._num_ctx = num_ctx
        self._temperature = temperature
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self._ollama_host)
        return self._client

    @staticmethod
    def _chunk_cache_path(chunk_index: int, save_json_dir: Path) -> Path:
        return save_json_dir / f"chunk_{chunk_index:03d}_analise.json"

    @staticmethod
    def _atomic_write_json(target_path: Path, content: str) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f"{target_path.name}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)

    def load_cached_chunk_analysis(
        self, chunk_index: int, save_json_dir: Path
    ) -> ChunkAnalysisResult | None:
        cache_path = self._chunk_cache_path(chunk_index, save_json_dir)
        if not cache_path.exists():
            return None
        return ChunkAnalysisResult.model_validate_json(
            cache_path.read_text(encoding="utf-8")
        )

    def _chat_structured(
        self,
        *,
        model: AllowedLLMModel,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[TModel],
        keep_alive: int | None = None,
        max_attempts: int = 3,
    ) -> TModel:
        client = self._get_client()
        schema = schema_model.model_json_schema()
        last_exc: ValidationError | None = None

        for attempt in range(max_attempts):
            temperature = (
                self._temperature
                if attempt == 0
                else min(0.7, round(self._temperature + 0.15 * attempt, 2))
            )
            repeat_penalty = round(1.1 + 0.1 * attempt, 2)
            prompt = (
                user_prompt
                if attempt == 0
                else (
                    f"{user_prompt}\n\n"
                    "IMPORTANTE: Seja conciso, evite repeticoes e retorne um JSON valido completo."
                )
            )
            chat_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "format": schema,
                "options": {
                    "num_ctx": self._num_ctx,
                    "temperature": temperature,
                    "repeat_penalty": repeat_penalty,
                },
            }
            if keep_alive is not None:
                chat_kwargs["keep_alive"] = keep_alive

            response = client.chat(**chat_kwargs)
            try:
                return schema_model.model_validate_json(response.message.content)
            except ValidationError as exc:
                last_exc = exc

        assert last_exc is not None
        raise last_exc

    def analyze_chunk(
        self, chunk: TranscriptChunk, save_json_dir: Path
    ) -> ChunkAnalysisResult:
        cached = self.load_cached_chunk_analysis(chunk.chunk_index, save_json_dir)
        if cached is not None:
            return cached

        chunk_text = chunk.file_path.read_text(encoding="utf-8")
        time_range_label = (
            f"{format_timestamp(chunk.start_sec)} - {format_timestamp(chunk.end_sec)}"
        )

        system_prompt = (
            "Voce e um especialista em analise e organizacao de transcricoes em portugues. "
            "Sua tarefa e ler um trecho de conversa entre VOCE (microfone) e FONE (interlocutor), "
            "limpar vicios de linguagem oral e repeticoes sem inventar fatos, e extrair subtopicos estruturados. "
            "Se houver um bloco [CONTEXTO ANTERIOR - NÃO REPETIR], use-o apenas para entender pronomes e referencias, "
            "sem repetir seu conteudo na narrativa limpa."
        )
        user_prompt = (
            f"Analise o trecho #{chunk.chunk_index} ({time_range_label}).\n"
            f"Retorne chunk_index={chunk.chunk_index} e time_range_label='{time_range_label}'.\n\n"
            f"TRANSCRICAO DO TRECHO:\n{chunk_text}"
        )

        result = self._chat_structured(
            model=self._chunk_cleaner_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=ChunkAnalysisResult,
        )
        if result.chunk_index != chunk.chunk_index or not result.time_range_label:
            result = result.model_copy(
                update={
                    "chunk_index": chunk.chunk_index,
                    "time_range_label": time_range_label,
                }
            )

        cache_path = self._chunk_cache_path(chunk.chunk_index, save_json_dir)
        self._atomic_write_json(cache_path, result.model_dump_json(indent=2))
        return result

    def consolidate_topics(
        self, subject: str, chunk_results: list[ChunkAnalysisResult]
    ) -> FinalOrganizedNotes:
        serialized_chunks = [
            chunk.model_dump(mode="json") for chunk in chunk_results
        ]
        chunks_payload = json.dumps(serialized_chunks, ensure_ascii=False, indent=2)

        system_prompt = (
            "Voce e um arquiteto de informacao e redator tecnico em portugues. "
            "Recebera as analises estruturadas de todos os blocos cronologicos de uma reuniao/conversa. "
            "Sua tarefa e consolidar assuntos recorrentes que apareceram em blocos diferentes em grupos tematicos coesos, "
            "produzir uma visao geral executiva fiel aos fatos, listar pendencias/acoes globais e manter um resumo cronologico limpo."
        )
        user_prompt = (
            f"Assunto da sessao: {subject}\n\n"
            f"ANALISES DOS BLOCOS:\n{chunks_payload}"
        )

        return self._chat_structured(
            model=self._topic_organizer_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_model=FinalOrganizedNotes,
            keep_alive=0,
        )
