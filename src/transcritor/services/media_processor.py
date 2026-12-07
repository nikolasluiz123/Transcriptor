from pathlib import Path

import ffmpeg

from transcritor.models.domain import NormalizedAudioPair


class AudioMediaProcessor:
    """Executa normalizacao de audio 16kHz mono e compactacao estereo Opus via FFmpeg."""

    @staticmethod
    def _run_ffmpeg_stream(stream: object, action_label: str) -> None:
        try:
            ffmpeg.run(stream, overwrite_output=True, quiet=True)
        except ffmpeg.Error as exc:
            stderr_msg = (
                exc.stderr.decode("utf-8", errors="replace")
                if exc.stderr
                else str(exc)
            )
            raise RuntimeError(f"Falha no FFmpeg ({action_label}): {stderr_msg}") from exc

    def normalize_for_whisper(
        self, raw_mic: Path, raw_headphone: Path, audio_dir: Path
    ) -> NormalizedAudioPair:
        if not raw_mic.exists():
            raise FileNotFoundError(f"Audio bruto do microfone nao encontrado: {raw_mic}")
        if not raw_headphone.exists():
            raise FileNotFoundError(
                f"Audio bruto do fone nao encontrado: {raw_headphone}"
            )

        audio_dir.mkdir(parents=True, exist_ok=True)
        mic_16k_path = audio_dir / "norm_mic_16k.wav"
        headphone_16k_path = audio_dir / "norm_fone_16k.wav"

        mic_stream = ffmpeg.input(str(raw_mic)).output(
            str(mic_16k_path), ar=16000, ac=1, acodec="pcm_s16le"
        )
        self._run_ffmpeg_stream(mic_stream, "normalizacao microfone")

        phone_stream = ffmpeg.input(str(raw_headphone)).output(
            str(headphone_16k_path), ar=16000, ac=1, acodec="pcm_s16le"
        )
        self._run_ffmpeg_stream(phone_stream, "normalizacao fone")

        return NormalizedAudioPair(
            mic_16k_path=mic_16k_path,
            headphone_16k_path=headphone_16k_path,
        )

    def archive_stereo_opus(
        self,
        raw_mic: Path,
        raw_headphone: Path,
        output_ogg: Path,
        delete_wavs: bool,
    ) -> Path:
        if not raw_mic.exists():
            raise FileNotFoundError(f"Audio bruto do microfone nao encontrado: {raw_mic}")
        if not raw_headphone.exists():
            raise FileNotFoundError(
                f"Audio bruto do fone nao encontrado: {raw_headphone}"
            )

        output_ogg.parent.mkdir(parents=True, exist_ok=True)

        mic_mono = ffmpeg.input(str(raw_mic)).audio.filter(
            "aformat", channel_layouts="mono"
        )
        phone_mono = ffmpeg.input(str(raw_headphone)).audio.filter(
            "aformat", channel_layouts="mono"
        )
        stereo = ffmpeg.filter(
            [mic_mono, phone_mono], "join", inputs=2, channel_layout="stereo"
        )
        out_stream = ffmpeg.output(
            stereo, str(output_ogg), acodec="libopus", audio_bitrate="64k"
        )
        self._run_ffmpeg_stream(out_stream, "compactacao estereo opus")

        if delete_wavs and output_ogg.exists():
            for wav_path in (
                raw_mic,
                raw_headphone,
                output_ogg.parent / "norm_mic_16k.wav",
                output_ogg.parent / "norm_fone_16k.wav",
            ):
                if wav_path.exists():
                    wav_path.unlink()

        return output_ogg
