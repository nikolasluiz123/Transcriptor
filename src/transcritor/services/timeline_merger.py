import os
import re
from pathlib import Path

from transcritor.models.domain import MergedTranscript, SpeakerRole, TranscriptSegment

_LINE_RE = re.compile(
    r"^\[(?P<start>[\d:hms]+)\s*-\s*(?P<end>[\d:hms]+)\]\s*(?P<speaker>VOCE|FONE):\s*(?P<text>.+)$"
)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp(label: str) -> float:
    if "m" in label and "s" in label:
        match = re.match(r"(?:(\d+)h)?(\d+)m(\d+)s", label)
        if match:
            h = int(match.group(1) or 0)
            m = int(match.group(2))
            s = int(match.group(3))
            return float(h * 3600 + m * 60 + s)
    parts = [int(p) for p in label.split(":")]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return 0.0


class TimelineMerger:
    """Mescla segmentos de VOCE e FONE em ordem cronologica e grava transcricao_completa.txt."""

    def __init__(self, coalesce_gap_sec: float = 1.5) -> None:
        self._coalesce_gap_sec = coalesce_gap_sec

    def merge_segments(
        self,
        mic_segments: list[TranscriptSegment],
        phone_segments: list[TranscriptSegment],
    ) -> list[TranscriptSegment]:
        combined = sorted(
            [*mic_segments, *phone_segments],
            key=lambda s: (s.start_sec, s.end_sec),
        )
        if not combined:
            return []

        merged: list[TranscriptSegment] = [combined[0]]
        for seg in combined[1:]:
            prev = merged[-1]
            gap = seg.start_sec - prev.end_sec
            if seg.speaker == prev.speaker and gap < self._coalesce_gap_sec:
                merged[-1] = TranscriptSegment(
                    speaker=prev.speaker,
                    start_sec=prev.start_sec,
                    end_sec=max(prev.end_sec, seg.end_sec),
                    text=f"{prev.text} {seg.text}".strip(),
                    avg_logprob=round((prev.avg_logprob + seg.avg_logprob) / 2.0, 4),
                )
            else:
                merged.append(seg)

        return merged

    def merge_and_save(
        self,
        mic_segments: list[TranscriptSegment],
        phone_segments: list[TranscriptSegment],
        output_path: Path,
    ) -> MergedTranscript:
        merged = self.merge_segments(mic_segments, phone_segments)
        total_duration = max((s.end_sec for s in merged), default=0.0)

        lines = [
            f"[{format_timestamp(s.start_sec)} - {format_timestamp(s.end_sec)}] {s.speaker}: {s.text}"
            for s in merged
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.name}.tmp")
        tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp_path, output_path)

        return MergedTranscript(
            full_text_path=output_path,
            segments=merged,
            total_duration_sec=total_duration,
        )

    @staticmethod
    def load_from_file(full_text_path: Path) -> MergedTranscript:
        if not full_text_path.exists():
            raise FileNotFoundError(
                f"Arquivo de transcricao completa nao encontrado: {full_text_path}"
            )
        segments: list[TranscriptSegment] = []
        for raw_line in full_text_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = _LINE_RE.match(line)
            if not match:
                continue
            speaker: SpeakerRole = match.group("speaker")  # type: ignore[assignment]
            segments.append(
                TranscriptSegment(
                    speaker=speaker,
                    start_sec=parse_timestamp(match.group("start")),
                    end_sec=parse_timestamp(match.group("end")),
                    text=match.group("text").strip(),
                )
            )
        total_duration = max((s.end_sec for s in segments), default=0.0)
        return MergedTranscript(
            full_text_path=full_text_path,
            segments=segments,
            total_duration_sec=total_duration,
        )
