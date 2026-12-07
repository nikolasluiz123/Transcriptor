from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import Literal

type SpeakerRole = Literal["VOCE", "FONE"]
type AllowedLLMModel = Literal["gemma4:12b", "gemma4:26b"]


class PipelineStage(IntEnum):
    CREATED = 0
    RECORDED = 10
    AUDIO_NORMALIZED = 20
    TRANSCRIBED = 30
    CHUNKED = 40
    CHUNKS_ANALYZED = 50
    COMPLETED = 60


@dataclass(slots=True, frozen=True)
class PipelineConfig:
    base_history_dir: Path = Path("historico")
    whisper_model_size: str = "large-v3"
    whisper_compute_type: str = "float16"
    chunk_cleaner_model: AllowedLLMModel = "gemma4:12b"
    topic_organizer_model: AllowedLLMModel = "gemma4:26b"
    ollama_host: str = "http://localhost:11434"
    ollama_num_ctx: int = 16384
    ollama_temperature: float = 0.1
    chunk_target_seconds: int = 600
    chunk_max_words: int = 2200
    context_overlap_utterances: int = 3
    keep_uncompressed_wavs: bool = False


@dataclass(slots=True, frozen=True)
class SessionWorkspace:
    session_id: str
    subject: str
    created_at: datetime
    root_dir: Path
    state_file_path: Path
    audio_dir: Path
    raw_transcript_dir: Path
    chunks_dir: Path
    intermediate_json_dir: Path
    final_markdown_path: Path


@dataclass(slots=True, frozen=True)
class AudioCaptureResult:
    raw_mic_path: Path
    raw_headphone_path: Path
    mic_sample_rate: int
    headphone_sample_rate: int
    duration_seconds: float
    mic_device_name: str
    headphone_device_name: str


@dataclass(slots=True, frozen=True)
class NormalizedAudioPair:
    mic_16k_path: Path
    headphone_16k_path: Path


@dataclass(slots=True, frozen=True)
class TranscriptSegment:
    speaker: SpeakerRole
    start_sec: float
    end_sec: float
    text: str
    avg_logprob: float = 0.0


@dataclass(slots=True, frozen=True)
class MergedTranscript:
    full_text_path: Path
    segments: list[TranscriptSegment]
    total_duration_sec: float


@dataclass(slots=True, frozen=True)
class TranscriptChunk:
    chunk_index: int
    file_path: Path
    start_sec: float
    end_sec: float
    word_count: int
    context_header: list[TranscriptSegment] = field(default_factory=list)
    segments: list[TranscriptSegment] = field(default_factory=list)
