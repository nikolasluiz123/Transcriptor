import re
from pathlib import Path

from transcritor.models.domain import (
    MergedTranscript,
    SpeakerRole,
    TranscriptChunk,
    TranscriptSegment,
)
from transcritor.services.timeline_merger import format_timestamp, parse_timestamp

_CONTEXT_START = "[CONTEXTO ANTERIOR - NÃO REPETIR]"
_CONTEXT_END = "[/CONTEXTO ANTERIOR]"
_CHUNK_FILE_RE = re.compile(
    r"^chunk_(?P<idx>\d+)_(?P<start>[\dhms]+)-(?P<end>[\dhms]+)\.txt$"
)
_UTTERANCE_RE = re.compile(
    r"^\[(?P<start>[\d:hms]+)\s*-\s*(?P<end>[\d:hms]+)\]\s*(?P<speaker>VOCE|FONE):\s*(?P<text>.+)$"
)


def _format_filename_time(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:02d}m{secs:02d}s"


class TranscriptChunker:
    """Fatia a transcricao mesclada em arquivos menores respeitando pausas e limites."""

    def __init__(
        self,
        target_seconds: int = 600,
        max_words: int = 2200,
        context_overlap_utterances: int = 3,
    ) -> None:
        self._target_seconds = target_seconds
        self._max_words = max_words
        self._context_overlap_utterances = context_overlap_utterances

    @staticmethod
    def _count_words(text: str) -> int:
        return len(text.split())

    def create_chunk_files(
        self, transcript: MergedTranscript, chunks_dir: Path
    ) -> list[TranscriptChunk]:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        for old_file in chunks_dir.glob("chunk_*.txt"):
            old_file.unlink()

        segments = transcript.segments
        if not segments:
            return []

        groups: list[list[TranscriptSegment]] = []
        current_group: list[TranscriptSegment] = []
        current_words = 0
        group_start_sec = segments[0].start_sec

        for idx, seg in enumerate(segments):
            seg_words = self._count_words(seg.text)
            if not current_group:
                current_group.append(seg)
                current_words = seg_words
                group_start_sec = seg.start_sec
                continue

            elapsed = seg.start_sec - group_start_sec
            prev_seg = current_group[-1]
            pause_before = seg.start_sec - prev_seg.end_sec

            exceeds_words = (current_words + seg_words) > self._max_words
            reached_target_with_pause = (
                elapsed >= self._target_seconds * 0.85 and pause_before >= 1.0
            )
            exceeds_hard_time = elapsed >= self._target_seconds

            if exceeds_words or reached_target_with_pause or exceeds_hard_time:
                groups.append(current_group)
                current_group = [seg]
                current_words = seg_words
                group_start_sec = seg.start_sec
            else:
                current_group.append(seg)
                current_words += seg_words

        if current_group:
            groups.append(current_group)

        chunks: list[TranscriptChunk] = []
        for idx, group in enumerate(groups, start=1):
            context_header: list[TranscriptSegment] = []
            if idx > 1 and self._context_overlap_utterances > 0:
                prev_group = groups[idx - 2]
                context_header = prev_group[-self._context_overlap_utterances :]

            start_sec = group[0].start_sec
            end_sec = group[-1].end_sec
            word_count = sum(self._count_words(s.text) for s in group)

            filename = (
                f"chunk_{idx:03d}_"
                f"{_format_filename_time(start_sec)}-{_format_filename_time(end_sec)}.txt"
            )
            file_path = chunks_dir / filename

            lines: list[str] = []
            if context_header:
                lines.append(_CONTEXT_START)
                for ctx_seg in context_header:
                    lines.append(
                        f"[{format_timestamp(ctx_seg.start_sec)} - {format_timestamp(ctx_seg.end_sec)}] "
                        f"{ctx_seg.speaker}: {ctx_seg.text}"
                    )
                lines.append(_CONTEXT_END)
                lines.append("")

            for seg in group:
                lines.append(
                    f"[{format_timestamp(seg.start_sec)} - {format_timestamp(seg.end_sec)}] "
                    f"{seg.speaker}: {seg.text}"
                )

            file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            chunks.append(
                TranscriptChunk(
                    chunk_index=idx,
                    file_path=file_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    word_count=word_count,
                    context_header=context_header,
                    segments=group,
                )
            )

        return chunks

    @staticmethod
    def _parse_utterance(line: str) -> TranscriptSegment | None:
        match = _UTTERANCE_RE.match(line.strip())
        if not match:
            return None
        speaker: SpeakerRole = match.group("speaker")  # type: ignore[assignment]
        return TranscriptSegment(
            speaker=speaker,
            start_sec=parse_timestamp(match.group("start")),
            end_sec=parse_timestamp(match.group("end")),
            text=match.group("text").strip(),
        )

    def load_existing_chunks(self, chunks_dir: Path) -> list[TranscriptChunk]:
        if not chunks_dir.exists():
            return []

        chunks: list[TranscriptChunk] = []
        for file_path in sorted(chunks_dir.glob("chunk_*.txt")):
            name_match = _CHUNK_FILE_RE.match(file_path.name)
            if not name_match:
                continue

            chunk_index = int(name_match.group("idx"))
            file_start = parse_timestamp(name_match.group("start"))
            file_end = parse_timestamp(name_match.group("end"))

            in_context = False
            context_header: list[TranscriptSegment] = []
            segments: list[TranscriptSegment] = []

            for raw_line in file_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if stripped == _CONTEXT_START:
                    in_context = True
                    continue
                if stripped == _CONTEXT_END:
                    in_context = False
                    continue

                seg = self._parse_utterance(stripped)
                if seg is None:
                    continue
                if in_context:
                    context_header.append(seg)
                else:
                    segments.append(seg)

            start_sec = segments[0].start_sec if segments else file_start
            end_sec = segments[-1].end_sec if segments else file_end
            word_count = sum(self._count_words(s.text) for s in segments)

            chunks.append(
                TranscriptChunk(
                    chunk_index=chunk_index,
                    file_path=file_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    word_count=word_count,
                    context_header=context_header,
                    segments=segments,
                )
            )

        return sorted(chunks, key=lambda c: c.chunk_index)
