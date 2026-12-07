import json
import os
from datetime import datetime
from pathlib import Path

from transcritor.models.domain import PipelineStage, SessionWorkspace, TranscriptSegment
from transcritor.models.state import SessionState


class SessionStateStore:
    """Leitura e escrita atomica de estado_sessao.json e checkpoints intermediarios."""

    @staticmethod
    def _atomic_write_text(target_path: Path, content: str) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f"{target_path.name}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)

    def load(self, workspace: SessionWorkspace) -> SessionState:
        if not workspace.state_file_path.exists():
            raise FileNotFoundError(
                f"Arquivo de estado nao encontrado: {workspace.state_file_path}"
            )
        raw_text = workspace.state_file_path.read_text(encoding="utf-8")
        return SessionState.model_validate_json(raw_text)

    def save(self, workspace: SessionWorkspace, state: SessionState) -> SessionState:
        updated = state.model_copy(update={"updated_at": datetime.now()})
        payload = updated.model_dump_json(indent=2)
        self._atomic_write_text(workspace.state_file_path, payload)
        return updated

    def list_incomplete_sessions(
        self, workspaces: list[SessionWorkspace]
    ) -> list[tuple[SessionWorkspace, SessionState]]:
        incomplete: list[tuple[SessionWorkspace, SessionState]] = []
        for workspace in workspaces:
            if not workspace.state_file_path.exists():
                continue
            state = self.load(workspace)
            if state.current_stage < PipelineStage.COMPLETED:
                incomplete.append((workspace, state))
        return incomplete

    def save_segments(self, path: Path, segments: list[TranscriptSegment]) -> None:
        serialized = [
            {
                "speaker": seg.speaker,
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "text": seg.text,
                "avg_logprob": seg.avg_logprob,
            }
            for seg in segments
        ]
        self._atomic_write_text(
            path, json.dumps(serialized, ensure_ascii=False, indent=2)
        )

    def load_segments(self, path: Path) -> list[TranscriptSegment]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            TranscriptSegment(
                speaker=item["speaker"],
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                text=str(item["text"]),
                avg_logprob=float(item.get("avg_logprob", 0.0)),
            )
            for item in raw
        ]
