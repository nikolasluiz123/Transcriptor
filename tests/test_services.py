import json
import wave
from pathlib import Path
from types import SimpleNamespace

from transcritor.models.domain import SessionWorkspace, TranscriptSegment
from transcritor.models.llm_schemas import (
    ChunkAnalysisResult,
    ConsolidatedTopicGroup,
    ExtractedSubtopic,
    FinalOrganizedNotes,
)
from transcritor.services.chunker import TranscriptChunker
from transcritor.services.media_processor import AudioMediaProcessor
from transcritor.services.recorder import DualChannelRecorder
from transcritor.services.report_writer import MarkdownReportWriter
from transcritor.services.text_analyzer import OllamaTextAnalyzer
from transcritor.services.timeline_merger import TimelineMerger


def _write_silent_wav(path: Path, sample_rate: int = 48000, channels: int = 2, duration_sec: float = 0.2) -> None:
    n_frames = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * (n_frames * channels * 2))


def test_recorder_silence_frame_calculation() -> None:
    missing = DualChannelRecorder.calculate_missing_frames(
        delta_t=1.0, sample_rate=48000, frames_received=1024
    )
    assert missing == 48000 - 1024
    assert (
        DualChannelRecorder.calculate_missing_frames(
            delta_t=0.01, sample_rate=48000, frames_received=1024
        )
        == 0
    )


def test_recorder_manages_wasapi_streams_on_creator_thread(
    tmp_path: Path, monkeypatch
) -> None:
    import signal
    import sys
    import threading
    import time

    creator_thread_id = threading.get_ident()
    lifecycle_thread_ids: list[tuple[str, int]] = []

    class FakeStream:
        def __init__(self, callback) -> None:
            self._callback = callback
            self._active = False

        def start_stream(self) -> None:
            lifecycle_thread_ids.append(("start_stream", threading.get_ident()))
            self._active = True
            self._callback(b"\x01\x00" * 1024, 512, {}, 0)

        def is_active(self) -> bool:
            return self._active

        def stop_stream(self) -> None:
            lifecycle_thread_ids.append(("stop_stream", threading.get_ident()))
            self._active = False

        def close(self) -> None:
            lifecycle_thread_ids.append(("close", threading.get_ident()))

    class FakePyAudio:
        def __init__(self) -> None:
            lifecycle_thread_ids.append(("init", threading.get_ident()))

        def get_host_api_info_by_type(self, host_api: int) -> dict:
            return {"defaultInputDevice": 1, "defaultOutputDevice": 2}

        def get_device_info_by_index(self, idx: int) -> dict:
            if idx == 1:
                return {
                    "index": 1,
                    "name": "Mic Fake",
                    "defaultSampleRate": 48000.0,
                    "maxInputChannels": 2,
                    "isLoopbackDevice": False,
                }
            return {
                "index": 2,
                "name": "Fone Fake",
                "defaultSampleRate": 48000.0,
                "maxInputChannels": 0,
                "isLoopbackDevice": False,
            }

        def get_loopback_device_info_generator(self):
            yield {
                "index": 3,
                "name": "Fone Fake [Loopback]",
                "defaultSampleRate": 48000.0,
                "maxInputChannels": 2,
                "isLoopbackDevice": True,
            }

        def get_sample_size(self, fmt: int) -> int:
            return 2

        def open(self, **kwargs) -> FakeStream:
            lifecycle_thread_ids.append(("open", threading.get_ident()))
            return FakeStream(kwargs["stream_callback"])

        def terminate(self) -> None:
            lifecycle_thread_ids.append(("terminate", threading.get_ident()))

    fake_module = SimpleNamespace(
        PyAudio=FakePyAudio,
        paWASAPI=13,
        paInt16=8,
        paContinue=0,
        paComplete=1,
    )
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_module)

    timer = threading.Timer(0.15, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    result = DualChannelRecorder().record_until_interrupt(tmp_path)
    timer.join()

    assert result.raw_mic_path.exists()
    assert result.raw_headphone_path.exists()
    assert all(tid == creator_thread_id for _, tid in lifecycle_thread_ids)
    with wave.open(str(result.raw_mic_path), "rb") as wf:
        assert wf.getnframes() >= 512
    with wave.open(str(result.raw_headphone_path), "rb") as wf:
        assert wf.getnframes() >= 512


def test_media_processor_ffmpeg_normalize_and_opus(tmp_path: Path) -> None:
    raw_mic = tmp_path / "raw_mic.wav"
    raw_fone = tmp_path / "raw_fone.wav"
    _write_silent_wav(raw_mic, sample_rate=44100, channels=1, duration_sec=0.2)
    _write_silent_wav(raw_fone, sample_rate=48000, channels=2, duration_sec=0.2)

    processor = AudioMediaProcessor()
    pair = processor.normalize_for_whisper(raw_mic, raw_fone, tmp_path)
    assert pair.mic_16k_path.exists()
    assert pair.headphone_16k_path.exists()

    with wave.open(str(pair.mic_16k_path), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

    ogg_path = tmp_path / "conversa_estereo.ogg"
    processor.archive_stereo_opus(raw_mic, raw_fone, ogg_path, delete_wavs=True)
    assert ogg_path.exists() and ogg_path.stat().st_size > 0
    assert not raw_mic.exists()
    assert not raw_fone.exists()


def test_timeline_merger_and_chunker_roundtrip(tmp_path: Path) -> None:
    mic_segments = [
        TranscriptSegment(speaker="VOCE", start_sec=0.0, end_sec=2.0, text="Oi pessoal."),
        TranscriptSegment(speaker="VOCE", start_sec=2.8, end_sec=5.0, text="Vamos comecar."),
        TranscriptSegment(speaker="VOCE", start_sec=20.0, end_sec=24.0, text="Sobre o banco de dados."),
    ]
    phone_segments = [
        TranscriptSegment(speaker="FONE", start_sec=6.0, end_sec=10.0, text="Beleza, vamos la."),
        TranscriptSegment(speaker="FONE", start_sec=25.5, end_sec=30.0, text="Podemos usar Postgres."),
    ]

    merger = TimelineMerger(coalesce_gap_sec=1.5)
    full_path = tmp_path / "transcricao_completa.txt"
    merged = merger.merge_and_save(mic_segments, phone_segments, full_path)

    assert len(merged.segments) == 4
    assert merged.segments[0].text == "Oi pessoal. Vamos comecar."

    reloaded = merger.load_from_file(full_path)
    assert len(reloaded.segments) == 4

    chunker = TranscriptChunker(
        target_seconds=15, max_words=500, context_overlap_utterances=2
    )
    chunks_dir = tmp_path / "chunks"
    chunks = chunker.create_chunk_files(merged, chunks_dir)
    assert len(chunks) == 2
    assert len(chunks[1].context_header) == 2
    assert "[CONTEXTO ANTERIOR - NÃO REPETIR]" in chunks[1].file_path.read_text(
        encoding="utf-8"
    )

    reloaded_chunks = chunker.load_existing_chunks(chunks_dir)
    assert len(reloaded_chunks) == 2
    assert len(reloaded_chunks[1].context_header) == 2
    assert len(reloaded_chunks[1].segments) == len(chunks[1].segments)


def test_ollama_analyzer_cache_and_report_writer(tmp_path: Path) -> None:
    calls: list[dict] = []

    class FakeOllamaClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            model = kwargs["model"]
            if model == "gemma4:12b":
                payload = ChunkAnalysisResult(
                    chunk_index=1,
                    time_range_label="00:00 - 00:10",
                    cleaned_narrative="Conversa inicial sobre a API.",
                    subtopics=[
                        ExtractedSubtopic(
                            topic_title="Arquitetura API",
                            cleaned_points=["Definir endpoints REST"],
                            speakers_involved=["VOCE", "FONE"],
                            decisions_or_actions=["Criar contrato OpenAPI"],
                        )
                    ],
                ).model_dump_json()
            else:
                payload = FinalOrganizedNotes(
                    executive_overview="Reuniao definiu arquitetura da API.",
                    topic_groups=[
                        ConsolidatedTopicGroup(
                            group_title="Arquitetura API",
                            time_occurrences=["00:00 - 00:10"],
                            synthesis="Acordado uso de OpenAPI.",
                            key_points=["Endpoints REST"],
                            decisions=["Criar contrato OpenAPI"],
                        )
                    ],
                    global_action_items=["Criar contrato OpenAPI"],
                    cleaned_chronological_log=["00:00 - 00:10: Arquitetura API"],
                ).model_dump_json()
            return SimpleNamespace(message=SimpleNamespace(content=payload))

    chunk_file = tmp_path / "chunk_001_00m00s-00m10s.txt"
    chunk_file.write_text("[00:00 - 00:10] VOCE: Vamos definir a API.\n", encoding="utf-8")

    chunker = TranscriptChunker()
    chunks = chunker.load_existing_chunks(tmp_path)

    analyzer = OllamaTextAnalyzer(client=FakeOllamaClient())
    res1 = analyzer.analyze_chunk(chunks[0], tmp_path)
    res2 = analyzer.analyze_chunk(chunks[0], tmp_path)  # Deve vir do cache!
    assert res1 == res2
    assert len(calls) == 1
    assert calls[0]["options"]["num_ctx"] == 16384
    assert calls[0]["options"]["temperature"] == 0.1

    notes = analyzer.consolidate_topics("Reuniao API", [res1])
    assert len(calls) == 2
    assert calls[1]["keep_alive"] == 0

    from datetime import datetime

    ws = SessionWorkspace(
        session_id="2026-12-06_20-30_reuniao-api",
        subject="Reuniao API",
        created_at=datetime(2026, 12, 6, 20, 30),
        root_dir=tmp_path,
        state_file_path=tmp_path / "estado_sessao.json",
        audio_dir=tmp_path / "audio",
        raw_transcript_dir=tmp_path / "transcricao_bruta",
        chunks_dir=tmp_path / "chunks",
        intermediate_json_dir=tmp_path,
        final_markdown_path=tmp_path / "notas_organizadas.md",
    )
    report_path = MarkdownReportWriter().write_report(ws, notes, duration_sec=65.0)
    md_text = report_path.read_text(encoding="utf-8")
    assert "# Reuniao API" in md_text
    assert "## Visão Geral Executiva" in md_text
    assert "- [ ] Criar contrato OpenAPI" in md_text


def test_whisper_transcriber_loads_16k_wav_as_float32_ndarray(tmp_path: Path) -> None:
    import numpy as np
    import pytest

    from transcritor.services.transcriber import WhisperTranscriber

    wav_16k = tmp_path / "mic_16k.wav"
    samples = (np.sin(np.linspace(0, 10, 1600)) * 16384).astype(np.int16)
    with wave.open(str(wav_16k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())

    captured_inputs: list[object] = []

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            captured_inputs.append(audio)
            seg = SimpleNamespace(start=0.0, end=0.1, text=" Ola mundo ", avg_logprob=-0.12)
            return iter([seg]), SimpleNamespace(language="pt")

    transcriber = WhisperTranscriber(device="cpu", compute_type="int8")
    transcriber._model = FakeModel()

    segments = transcriber.transcribe_channel(wav_16k, "VOCE")
    assert len(captured_inputs) == 1
    assert isinstance(captured_inputs[0], np.ndarray)
    assert captured_inputs[0].dtype == np.float32
    assert captured_inputs[0].shape == (1600,)
    assert len(segments) == 1
    assert segments[0].speaker == "VOCE"
    assert segments[0].text == "Ola mundo"

    empty_wav = tmp_path / "empty_16k.wav"
    with wave.open(str(empty_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")
    assert transcriber.transcribe_channel(empty_wav, "FONE") == []
    assert len(captured_inputs) == 1

    bad_wav = tmp_path / "bad_48k.wav"
    with wave.open(str(bad_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00" * 100)
    with pytest.raises(ValueError, match="WAV esperado em 16kHz mono 16-bit PCM"):
        transcriber.transcribe_channel(bad_wav, "VOCE")


def test_ollama_analyzer_retries_on_truncated_json(tmp_path: Path) -> None:
    import pytest
    from pydantic import ValidationError

    calls: list[dict] = []

    class TruncatedThenValidClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                # Simula JSON truncado por limite de contexto/repeticao
                return SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"chunk_index": 1, "time_range_label": "00:00 - 00:10", "cleaned_narrative": "texto cortado'
                    )
                )
            payload = ChunkAnalysisResult(
                chunk_index=1,
                time_range_label="00:00 - 00:10",
                cleaned_narrative="Narrativa limpa.",
                subtopics=[],
            ).model_dump_json()
            return SimpleNamespace(message=SimpleNamespace(content=payload))

    chunk_file = tmp_path / "chunk_001_00m00s-00m10s.txt"
    chunk_file.write_text("[00:00 - 00:10] VOCE: Teste.\n", encoding="utf-8")
    chunks = TranscriptChunker().load_existing_chunks(tmp_path)

    analyzer = OllamaTextAnalyzer(client=TruncatedThenValidClient())
    result = analyzer.analyze_chunk(chunks[0], tmp_path)

    assert result.cleaned_narrative == "Narrativa limpa."
    assert len(calls) == 2
    assert calls[0]["options"]["temperature"] == 0.1
    assert calls[0]["options"]["repeat_penalty"] == 1.1
    assert calls[1]["options"]["temperature"] > calls[0]["options"]["temperature"]
    assert calls[1]["options"]["repeat_penalty"] > calls[0]["options"]["repeat_penalty"]

    class AlwaysInvalidClient:
        def chat(self, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content='{"chunk_index": 1'))

    analyzer_fail = OllamaTextAnalyzer(client=AlwaysInvalidClient())
    with pytest.raises(ValidationError):
        analyzer_fail.analyze_chunk(chunks[0], tmp_path / "fail")
