from datetime import datetime
from pathlib import Path

from transcritor.infrastructure.hardware import HardwareResourceManager
from transcritor.infrastructure.state_store import SessionStateStore
from transcritor.infrastructure.workspace import WorkspaceManager
from transcritor.models.domain import PipelineStage, TranscriptSegment
from transcritor.models.state import SessionState


def test_workspace_sanitize_and_create(tmp_path: Path) -> None:
    mgr = WorkspaceManager(tmp_path)
    assert mgr.sanitize_subject('Reunião: API / v2? *teste*') == "reuniao-api-v2-teste"
    assert mgr.sanitize_subject("   ???   ") == "sessao"

    fixed_dt = datetime(2026, 12, 6, 20, 30)
    ws1 = mgr.create_session("Reunião de Arquitetura API", created_at=fixed_dt)
    ws2 = mgr.create_session("Reunião de Arquitetura API", created_at=fixed_dt)

    assert ws1.session_id == "2026-12-06_20-30_reuniao-de-arquitetura-api"
    assert ws2.session_id == "2026-12-06_20-30_reuniao-de-arquitetura-api-2"
    assert ws1.audio_dir.is_dir()
    assert ws1.chunks_dir.is_dir()
    assert ws1.intermediate_json_dir.is_dir()


def test_workspace_load_existing_by_path_or_session_id(tmp_path: Path) -> None:
    import pytest

    mgr = WorkspaceManager(tmp_path)
    created = mgr.create_session("Primeiro Teste", created_at=datetime(2026, 12, 6, 20, 58))

    loaded_by_path = mgr.load_existing_workspace(created.root_dir)
    assert loaded_by_path.root_dir == created.root_dir.resolve()
    assert loaded_by_path.session_id == created.session_id

    loaded_by_id = mgr.load_existing_workspace(Path(created.session_id))
    assert loaded_by_id.root_dir == created.root_dir.resolve()
    assert loaded_by_id.session_id == created.session_id

    with pytest.raises(FileNotFoundError, match="Pasta de sessao nao encontrada"):
        mgr.load_existing_workspace(Path("sessao-inexistente"))


def test_state_store_atomic_roundtrip_and_incomplete_filter(tmp_path: Path) -> None:
    mgr = WorkspaceManager(tmp_path)
    store = SessionStateStore()

    ws_done = mgr.create_session("Sessao Concluida", created_at=datetime(2026, 12, 6, 10, 0))
    ws_pending = mgr.create_session("Sessao Pendente", created_at=datetime(2026, 12, 6, 11, 0))

    store.save(
        ws_done,
        SessionState(
            session_id=ws_done.session_id,
            subject=ws_done.subject,
            created_at=ws_done.created_at,
            updated_at=ws_done.created_at,
            current_stage=PipelineStage.COMPLETED,
        ),
    )
    store.save(
        ws_pending,
        SessionState(
            session_id=ws_pending.session_id,
            subject=ws_pending.subject,
            created_at=ws_pending.created_at,
            updated_at=ws_pending.created_at,
            current_stage=PipelineStage.RECORDED,
        ),
    )

    loaded = store.load(ws_pending)
    assert loaded.current_stage == PipelineStage.RECORDED

    incomplete = store.list_incomplete_sessions(mgr.list_all_workspaces())
    assert len(incomplete) == 1
    assert incomplete[0][0].session_id == ws_pending.session_id

    segments = [
        TranscriptSegment(speaker="VOCE", start_sec=0.0, end_sec=2.5, text="Ola mundo"),
        TranscriptSegment(speaker="FONE", start_sec=3.0, end_sec=5.0, text="Tudo bem"),
    ]
    seg_path = ws_pending.raw_transcript_dir / "segments_mic.json"
    store.save_segments(seg_path, segments)
    reloaded_segments = store.load_segments(seg_path)
    assert reloaded_segments == segments


def test_hardware_manager_registers_cuda_dlls() -> None:
    hw = HardwareResourceManager()
    dirs = hw.register_cuda_dll_directories()
    assert len(dirs) >= 1
    assert all(d.is_dir() for d in dirs)
