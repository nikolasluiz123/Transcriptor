import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from transcritor.models.domain import SessionWorkspace

_INVALID_WIN_CHARS_RE = re.compile(r'[:?*\\/<>|"]')
_NON_SLUG_CHARS_RE = re.compile(r"[^a-z0-9\s_-]+")
_WHITESPACE_OR_SEP_RE = re.compile(r"[\s_-]+")


class WorkspaceManager:
    """Gerencia a criacao e o carregamento das pastas de sessao no historico."""

    def __init__(self, base_history_dir: Path) -> None:
        self._base_history_dir = base_history_dir

    @property
    def base_history_dir(self) -> Path:
        return self._base_history_dir

    @staticmethod
    def sanitize_subject(subject: str, max_length: int = 80) -> str:
        normalized = unicodedata.normalize("NFKD", subject.strip())
        ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
        cleaned = _INVALID_WIN_CHARS_RE.sub(" ", ascii_text)
        cleaned = _NON_SLUG_CHARS_RE.sub(" ", cleaned)
        slug = _WHITESPACE_OR_SEP_RE.sub("-", cleaned).strip("-")
        if len(slug) > max_length:
            slug = slug[:max_length].rstrip("-")
        return slug or "sessao"

    def _build_workspace(
        self,
        session_id: str,
        subject: str,
        created_at: datetime,
        root_dir: Path,
    ) -> SessionWorkspace:
        audio_dir = root_dir / "audio"
        raw_transcript_dir = root_dir / "transcricao_bruta"
        chunks_dir = raw_transcript_dir / "chunks"
        intermediate_json_dir = root_dir / "analise_intermediaria"
        state_file_path = root_dir / "estado_sessao.json"
        final_markdown_path = root_dir / "notas_organizadas.md"

        return SessionWorkspace(
            session_id=session_id,
            subject=subject,
            created_at=created_at,
            root_dir=root_dir,
            state_file_path=state_file_path,
            audio_dir=audio_dir,
            raw_transcript_dir=raw_transcript_dir,
            chunks_dir=chunks_dir,
            intermediate_json_dir=intermediate_json_dir,
            final_markdown_path=final_markdown_path,
        )

    def create_session(
        self, subject: str, created_at: datetime | None = None
    ) -> SessionWorkspace:
        now = created_at or datetime.now()
        slug = self.sanitize_subject(subject)
        base_id = f"{now:%Y-%m-%d_%H-%M}_{slug}"

        self._base_history_dir.mkdir(parents=True, exist_ok=True)

        session_id = base_id
        root_dir = self._base_history_dir / session_id
        counter = 2
        while root_dir.exists():
            session_id = f"{base_id}-{counter}"
            root_dir = self._base_history_dir / session_id
            counter += 1

        workspace = self._build_workspace(
            session_id=session_id,
            subject=subject.strip() or "Sessao sem assunto",
            created_at=now,
            root_dir=root_dir,
        )

        workspace.root_dir.mkdir(parents=True, exist_ok=True)
        workspace.audio_dir.mkdir(parents=True, exist_ok=True)
        workspace.raw_transcript_dir.mkdir(parents=True, exist_ok=True)
        workspace.chunks_dir.mkdir(parents=True, exist_ok=True)
        workspace.intermediate_json_dir.mkdir(parents=True, exist_ok=True)

        return workspace

    def load_existing_workspace(self, session_dir: Path) -> SessionWorkspace:
        resolved = session_dir.resolve()
        if (not resolved.exists() or not resolved.is_dir()) and not session_dir.is_absolute():
            candidate = (self._base_history_dir / session_dir).resolve()
            if candidate.exists() and candidate.is_dir():
                resolved = candidate

        if not resolved.exists() or not resolved.is_dir():
            raise FileNotFoundError(f"Pasta de sessao nao encontrada: {session_dir}")

        state_file = resolved / "estado_sessao.json"
        if state_file.exists():
            raw = json.loads(state_file.read_text(encoding="utf-8"))
            session_id = str(raw.get("session_id") or resolved.name)
            subject = str(raw.get("subject") or resolved.name)
            created_raw = raw.get("created_at")
            created_at = (
                datetime.fromisoformat(created_raw)
                if created_raw
                else datetime.fromtimestamp(resolved.stat().st_ctime)
            )
        else:
            session_id = resolved.name
            subject = resolved.name
            created_at = datetime.fromtimestamp(resolved.stat().st_ctime)

        workspace = self._build_workspace(
            session_id=session_id,
            subject=subject,
            created_at=created_at,
            root_dir=resolved,
        )
        workspace.audio_dir.mkdir(parents=True, exist_ok=True)
        workspace.raw_transcript_dir.mkdir(parents=True, exist_ok=True)
        workspace.chunks_dir.mkdir(parents=True, exist_ok=True)
        workspace.intermediate_json_dir.mkdir(parents=True, exist_ok=True)
        return workspace

    def list_all_workspaces(self) -> list[SessionWorkspace]:
        if not self._base_history_dir.exists():
            return []

        workspaces: list[SessionWorkspace] = []
        for entry in sorted(self._base_history_dir.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "estado_sessao.json").exists():
                workspaces.append(self.load_existing_workspace(entry))
        return workspaces
