import wave
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from transcritor.infrastructure.hardware import HardwareResourceManager
from transcritor.models.domain import SpeakerRole, TranscriptSegment


class WhisperTranscriber:
    """Transcreve audio 16kHz mono usando faster-whisper e libera VRAM ao sair do contexto."""

    def __init__(
        self,
        model_size: str = "large-v3",
        compute_type: str = "float16",
        device: str = "cuda",
        hardware_manager: HardwareResourceManager | None = None,
    ) -> None:
        self._model_size = model_size
        self._compute_type = compute_type
        self._device = device
        self._hardware_manager = hardware_manager or HardwareResourceManager()
        self._model: Any = None

    def __enter__(self) -> "WhisperTranscriber":
        self._load_model()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.unload()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._hardware_manager.register_cuda_dll_directories()
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self._model_size,
            device=self._device,
            compute_type=self._compute_type,
        )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._hardware_manager.release_vram()

    @staticmethod
    def _load_wav_16k_mono_float32(wav_path: Path) -> np.ndarray:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            if channels != 1 or sample_width != 2 or sample_rate != 16000:
                raise ValueError(
                    f"WAV esperado em 16kHz mono 16-bit PCM, obtido "
                    f"{sample_rate}Hz, {channels} canal(is), {sample_width * 8}-bit: {wav_path}"
                )
            raw_frames = wf.readframes(wf.getnframes())

        if not raw_frames:
            return np.zeros(0, dtype=np.float32)

        return np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0

    def transcribe_channel(
        self, wav_path: Path, speaker: SpeakerRole
    ) -> list[TranscriptSegment]:
        if not wav_path.exists():
            raise FileNotFoundError(f"Arquivo WAV 16kHz nao encontrado: {wav_path}")

        audio = self._load_wav_16k_mono_float32(wav_path)
        if audio.size == 0:
            return []

        if self._model is None:
            self._load_model()

        segments_iter, _info = self._model.transcribe(
            audio,
            language="pt",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 600},
            condition_on_previous_text=True,
            hallucination_silence_threshold=2.0,
        )

        results: list[TranscriptSegment] = []
        for seg in segments_iter:
            text = seg.text.strip()
            if not text:
                continue
            results.append(
                TranscriptSegment(
                    speaker=speaker,
                    start_sec=round(float(seg.start), 2),
                    end_sec=round(float(seg.end), 2),
                    text=text,
                    avg_logprob=round(float(seg.avg_logprob), 4),
                )
            )
        return results
