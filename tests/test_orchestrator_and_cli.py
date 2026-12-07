import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from transcritor.cli import app
from transcritor.infrastructure.hardware import HardwareResourceManager
from transcritor.infrastructure.state_store import SessionStateStore
from transcritor.infrastructure.workspace import WorkspaceManager
from transcritor.models.domain import (
    AudioCaptureResult,
    PipelineConfig,
    PipelineStage,
    TranscriptSegment,
)
from transcritor.models.llm_schemas import (
    ChunkAnalysisResult,
    ConsolidatedTopicGroup,
    ExtractedSubtopic,
    FinalOrganizedNotes,
)
from transcritor.pipeline.orchestrator import PipelineOrchestrator
from transcritor.services.chunker import TranscriptChunker
from transcritor.services.text_analyzer import OllamaTextAnalyzer


def _write_wav(path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * 3200)


class FakeHardwareManager(HardwareResourceManager):
    def verify_audio_prerequisites(self) -> None:
        return None

    def verify_ai_prerequisites(
        self,
        require_whisper: bool = True,
        require_ollama: bool = True,
        ollama_host: str = "http://localhost:11434",
    ) -> None:
        return None


class FakeRecorder:
    def record_until_interrupt(self, audio_dir: Path, on_tick=None) -> AudioCaptureResult:
        mic = audio_dir / "raw_mic.wav"
        fone = audio_dir / "raw_fone.wav"
        _write_wav(mic)
        _write_wav(fone)
        return AudioCaptureResult(
            raw_mic_path=mic,
            raw_headphone_path=fone,
            mic_sample_rate=16000,
            headphone_sample_rate=16000,
            duration_seconds=35.0,
            mic_device_name="Fake Mic",
            headphone_device_name="Fake Fone",
        )


class FakeTranscriber:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    def transcribe_channel(self, wav_path: Path, speaker: str) -> list[TranscriptSegment]:
        if speaker == "VOCE":
            return [
                TranscriptSegment(speaker="VOCE", start_sec=0.0, end_sec=5.0, text="Primeiro ponto."),
                TranscriptSegment(speaker="VOCE", start_sec=20.0, end_sec=25.0, text="Segundo ponto."),
            ]
        return [
            TranscriptSegment(speaker="FONE", start_sec=6.0, end_sec=10.0, text="Concordo."),
        ]


def test_orchestrator_modular_execution_and_chunk_resume(tmp_path: Path) -> None:
    config = PipelineConfig(
        base_history_dir=tmp_path / "historico",
        chunk_target_seconds=12,
        keep_uncompressed_wavs=False,
    )
    state_store = SessionStateStore()
    fail_on_second_chunk = {"should_fail": True}
    analyzed_calls: list[int] = []

    class FlakyOllamaClient:
        def chat(self, **kwargs):
            model = kwargs["model"]
            if model == "gemma4:12b":
                user_msg = kwargs["messages"][1]["content"]
                idx = 1 if "#1" in user_msg else 2
                analyzed_calls.append(idx)
                if idx == 2 and fail_on_second_chunk["should_fail"]:
                    raise RuntimeError("Falha simulada no chunk 2")
                payload = ChunkAnalysisResult(
                    chunk_index=idx,
                    time_range_label="00:00 - 00:10",
                    cleaned_narrative=f"Resumo do chunk {idx}.",
                    subtopics=[
                        ExtractedSubtopic(
                            topic_title=f"Topico {idx}",
                            cleaned_points=[f"Ponto {idx}"],
                            speakers_involved=["VOCE"],
                        )
                    ],
                ).model_dump_json()
            else:
                payload = FinalOrganizedNotes(
                    executive_overview="Visao geral.",
                    topic_groups=[
                        ConsolidatedTopicGroup(
                            group_title="Topico Geral",
                            time_occurrences=["00:00 - 00:25"],
                            synthesis="Sintese.",
                            key_points=["Ponto 1", "Ponto 2"],
                        )
                    ],
                    global_action_items=[],
                    cleaned_chronological_log=["Bloco 1", "Bloco 2"],
                ).model_dump_json()
            return SimpleNamespace(message=SimpleNamespace(content=payload))

    orchestrator = PipelineOrchestrator(
        config=config,
        state_store=state_store,
        hardware_manager=FakeHardwareManager(),
        recorder=FakeRecorder(),  # type: ignore[arg-type]
        transcriber_factory=lambda: FakeTranscriber(),  # type: ignore[return-value]
        chunker=TranscriptChunker(target_seconds=12, max_words=500),
        text_analyzer=OllamaTextAnalyzer(client=FlakyOllamaClient()),
    )

    # 1. Apenas gravar
    ws = orchestrator.start_new_session("Teste Modular", stop_after=PipelineStage.RECORDED)
    st = state_store.load(ws)
    assert st.current_stage == PipelineStage.RECORDED

    # 2. Retomar ate chunks, depois tentar analisar chunks e falhar no chunk 2
    with pytest.raises(RuntimeError, match="Falha simulada no chunk 2"):
        orchestrator.resume_session(ws.root_dir, stop_after=PipelineStage.COMPLETED)

    st_after_fail = state_store.load(ws)
    assert st_after_fail.current_stage == PipelineStage.CHUNKED
    assert st_after_fail.analyzed_chunk_indices == [1]
    assert st_after_fail.last_error == "Falha simulada no chunk 2"

    # 3. Retomar apos corrigir falha: chunk 1 NAO deve ser reenviado ao Ollama
    fail_on_second_chunk["should_fail"] = False
    orchestrator.resume_session(ws.root_dir, stop_after=PipelineStage.COMPLETED)

    assert analyzed_calls == [1, 2, 2]
    st_final = state_store.load(ws)
    assert st_final.current_stage == PipelineStage.COMPLETED
    assert ws.final_markdown_path.exists()
    assert (ws.audio_dir / "conversa_estereo.ogg").exists()
    assert not (ws.audio_dir / "raw_mic.wav").exists()

    # 4. Reprocessar LLM
    analyzed_calls.clear()
    orchestrator.reprocess_llm_only(ws.root_dir)
    assert analyzed_calls == [1, 2]


def test_cli_pendentes_and_help(tmp_path: Path) -> None:
    runner = CliRunner()
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "iniciar" in help_res.stdout
    assert "gravar" in help_res.stdout
    assert "continuar" in help_res.stdout
    assert "pendentes" in help_res.stdout
    assert "reprocessar-llm" in help_res.stdout

    empty_res = runner.invoke(app, ["pendentes", "--historico", str(tmp_path)])
    assert empty_res.exit_code == 0
    assert "Nenhuma sessao encontrada" in empty_res.stdout
