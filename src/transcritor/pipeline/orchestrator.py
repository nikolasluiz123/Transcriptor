from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from transcritor.infrastructure.hardware import HardwareResourceManager
from transcritor.infrastructure.state_store import SessionStateStore
from transcritor.infrastructure.workspace import WorkspaceManager
from transcritor.models.domain import PipelineConfig, PipelineStage, SessionWorkspace
from transcritor.models.llm_schemas import ChunkAnalysisResult
from transcritor.models.state import SessionState
from transcritor.services.chunker import TranscriptChunker
from transcritor.services.media_processor import AudioMediaProcessor
from transcritor.services.recorder import DualChannelRecorder
from transcritor.services.report_writer import MarkdownReportWriter
from transcritor.services.text_analyzer import OllamaTextAnalyzer
from transcritor.services.timeline_merger import TimelineMerger
from transcritor.services.transcriber import WhisperTranscriber


class PipelineOrchestrator:
    """Coordena a maquina de estados do pipeline com checkpoints e retomada modular."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        workspace_manager: WorkspaceManager | None = None,
        state_store: SessionStateStore | None = None,
        hardware_manager: HardwareResourceManager | None = None,
        recorder: DualChannelRecorder | None = None,
        media_processor: AudioMediaProcessor | None = None,
        transcriber_factory: Callable[[], WhisperTranscriber] | None = None,
        timeline_merger: TimelineMerger | None = None,
        chunker: TranscriptChunker | None = None,
        text_analyzer: OllamaTextAnalyzer | None = None,
        report_writer: MarkdownReportWriter | None = None,
        on_status: Callable[[str], None] | None = None,
        on_record_tick: Callable[[float], None] | None = None,
    ) -> None:
        self._config = config or PipelineConfig()
        self._workspace_manager = workspace_manager or WorkspaceManager(
            self._config.base_history_dir
        )
        self._state_store = state_store or SessionStateStore()
        self._hardware_manager = hardware_manager or HardwareResourceManager()
        self._recorder = recorder or DualChannelRecorder()
        self._media_processor = media_processor or AudioMediaProcessor()
        self._transcriber_factory = transcriber_factory or (
            lambda: WhisperTranscriber(
                model_size=self._config.whisper_model_size,
                compute_type=self._config.whisper_compute_type,
                hardware_manager=self._hardware_manager,
            )
        )
        self._timeline_merger = timeline_merger or TimelineMerger()
        self._chunker = chunker or TranscriptChunker(
            target_seconds=self._config.chunk_target_seconds,
            max_words=self._config.chunk_max_words,
            context_overlap_utterances=self._config.context_overlap_utterances,
        )
        self._text_analyzer = text_analyzer or OllamaTextAnalyzer(
            chunk_cleaner_model=self._config.chunk_cleaner_model,
            topic_organizer_model=self._config.topic_organizer_model,
            ollama_host=self._config.ollama_host,
            num_ctx=self._config.ollama_num_ctx,
            temperature=self._config.ollama_temperature,
        )
        self._report_writer = report_writer or MarkdownReportWriter()
        self._on_status = on_status or (lambda _msg: None)
        self._on_record_tick = on_record_tick

    def _emit(self, message: str) -> None:
        self._on_status(message)

    def start_new_session(
        self,
        subject: str,
        stop_after: PipelineStage = PipelineStage.COMPLETED,
    ) -> SessionWorkspace:
        workspace = self._workspace_manager.create_session(subject)
        initial_state = SessionState(
            session_id=workspace.session_id,
            subject=workspace.subject,
            created_at=workspace.created_at,
            updated_at=workspace.created_at,
            current_stage=PipelineStage.CREATED,
            cleaner_model_used=self._config.chunk_cleaner_model,
            organizer_model_used=self._config.topic_organizer_model,
        )
        state = self._state_store.save(workspace, initial_state)
        return self._run_from_state(workspace, state, stop_after)

    def resume_session(
        self,
        session_dir: Path,
        stop_after: PipelineStage = PipelineStage.COMPLETED,
    ) -> SessionWorkspace:
        workspace = self._workspace_manager.load_existing_workspace(session_dir)
        state = self._state_store.load(workspace)
        return self._run_from_state(workspace, state, stop_after)

    def reprocess_llm_only(self, session_dir: Path) -> Path:
        workspace = self._workspace_manager.load_existing_workspace(session_dir)
        state = self._state_store.load(workspace)

        if state.current_stage < PipelineStage.CHUNKED:
            chunks = self._chunker.load_existing_chunks(workspace.chunks_dir)
            if not chunks:
                raise RuntimeError(
                    "A sessao ainda nao possui chunks gerados. "
                    "Execute 'transcritor continuar' primeiro."
                )

        for old_json in workspace.intermediate_json_dir.glob("chunk_*_analise.json"):
            old_json.unlink()

        reset_state = state.model_copy(
            update={
                "current_stage": PipelineStage.CHUNKED,
                "analyzed_chunk_indices": [],
                "cleaner_model_used": self._config.chunk_cleaner_model,
                "organizer_model_used": self._config.topic_organizer_model,
                "last_error": None,
            }
        )
        self._state_store.save(workspace, reset_state)
        self.resume_session(workspace.root_dir, stop_after=PipelineStage.COMPLETED)
        return workspace.final_markdown_path

    def _run_from_state(
        self,
        workspace: SessionWorkspace,
        state: SessionState,
        stop_after: PipelineStage,
    ) -> SessionWorkspace:
        try:
            if (
                state.current_stage < PipelineStage.RECORDED
                and stop_after >= PipelineStage.RECORDED
            ):
                self._emit("Verificando dispositivos de audio WASAPI e FFmpeg...")
                self._hardware_manager.verify_audio_prerequisites()
                self._emit(
                    "Gravando microfone + fone de ouvido (pressione Ctrl+C para encerrar)..."
                )
                capture = self._recorder.record_until_interrupt(
                    workspace.audio_dir, on_tick=self._on_record_tick
                )
                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.RECORDED,
                            "duration_seconds": capture.duration_seconds,
                            "mic_sample_rate": capture.mic_sample_rate,
                            "headphone_sample_rate": capture.headphone_sample_rate,
                            "mic_device_name": capture.mic_device_name,
                            "headphone_device_name": capture.headphone_device_name,
                            "last_error": None,
                        }
                    ),
                )
                self._emit(
                    f"Gravacao concluida ({capture.duration_seconds:.1f}s) e salva em {workspace.root_dir}."
                )

            if (
                state.current_stage < PipelineStage.AUDIO_NORMALIZED
                and stop_after >= PipelineStage.AUDIO_NORMALIZED
            ):
                self._emit("Normalizando canais de audio para 16 kHz mono...")
                self._media_processor.normalize_for_whisper(
                    workspace.audio_dir / "raw_mic.wav",
                    workspace.audio_dir / "raw_fone.wav",
                    workspace.audio_dir,
                )
                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.AUDIO_NORMALIZED,
                            "last_error": None,
                        }
                    ),
                )

            if (
                state.current_stage < PipelineStage.TRANSCRIBED
                and stop_after >= PipelineStage.TRANSCRIBED
            ):
                self._emit("Preparando Whisper (CUDA) para transcricao...")
                self._hardware_manager.verify_ai_prerequisites(
                    require_whisper=True, require_ollama=False
                )
                mic_segments_path = workspace.raw_transcript_dir / "segments_mic.json"
                phone_segments_path = workspace.raw_transcript_dir / "segments_fone.json"

                with self._transcriber_factory() as transcriber:
                    if not state.mic_transcribed or not mic_segments_path.exists():
                        self._emit("Transcrevendo canal VOCE (microfone)...")
                        mic_segments = transcriber.transcribe_channel(
                            workspace.audio_dir / "norm_mic_16k.wav", "VOCE"
                        )
                        self._state_store.save_segments(mic_segments_path, mic_segments)
                        state = self._state_store.save(
                            workspace,
                            state.model_copy(update={"mic_transcribed": True}),
                        )
                    else:
                        mic_segments = self._state_store.load_segments(mic_segments_path)

                    if not state.headphone_transcribed or not phone_segments_path.exists():
                        self._emit("Transcrevendo canal FONE (loopback)...")
                        phone_segments = transcriber.transcribe_channel(
                            workspace.audio_dir / "norm_fone_16k.wav", "FONE"
                        )
                        self._state_store.save_segments(
                            phone_segments_path, phone_segments
                        )
                        state = self._state_store.save(
                            workspace,
                            state.model_copy(update={"headphone_transcribed": True}),
                        )
                    else:
                        phone_segments = self._state_store.load_segments(
                            phone_segments_path
                        )

                self._emit("Mesclando linha do tempo em transcricao_completa.txt...")
                self._timeline_merger.merge_and_save(
                    mic_segments,
                    phone_segments,
                    workspace.raw_transcript_dir / "transcricao_completa.txt",
                )
                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.TRANSCRIBED,
                            "last_error": None,
                        }
                    ),
                )

            if (
                state.current_stage < PipelineStage.CHUNKED
                and stop_after >= PipelineStage.CHUNKED
            ):
                self._emit("Fatiando transcricao em blocos menores (chunks)...")
                merged = self._timeline_merger.load_from_file(
                    workspace.raw_transcript_dir / "transcricao_completa.txt"
                )
                chunks = self._chunker.create_chunk_files(merged, workspace.chunks_dir)
                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.CHUNKED,
                            "total_chunks": len(chunks),
                            "analyzed_chunk_indices": [],
                            "last_error": None,
                        }
                    ),
                )

            if (
                state.current_stage < PipelineStage.CHUNKS_ANALYZED
                and stop_after >= PipelineStage.CHUNKS_ANALYZED
            ):
                self._emit("Conectando ao Ollama para analise dos chunks...")
                self._hardware_manager.verify_ai_prerequisites(
                    require_whisper=False,
                    require_ollama=True,
                    ollama_host=self._config.ollama_host,
                )
                chunks = self._chunker.load_existing_chunks(workspace.chunks_dir)
                for chunk in chunks:
                    cached = self._text_analyzer.load_cached_chunk_analysis(
                        chunk.chunk_index, workspace.intermediate_json_dir
                    )
                    if cached is not None:
                        self._emit(
                            f"Chunk {chunk.chunk_index}/{len(chunks)} carregado do cache."
                        )
                    else:
                        self._emit(
                            f"Analisando chunk {chunk.chunk_index}/{len(chunks)} com {self._config.chunk_cleaner_model}..."
                        )
                    self._text_analyzer.analyze_chunk(
                        chunk, workspace.intermediate_json_dir
                    )
                    if chunk.chunk_index not in state.analyzed_chunk_indices:
                        updated_indices = sorted(
                            [*state.analyzed_chunk_indices, chunk.chunk_index]
                        )
                        state = self._state_store.save(
                            workspace,
                            state.model_copy(
                                update={
                                    "analyzed_chunk_indices": updated_indices,
                                    "cleaner_model_used": self._config.chunk_cleaner_model,
                                }
                            ),
                        )

                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.CHUNKS_ANALYZED,
                            "last_error": None,
                        }
                    ),
                )

            if (
                state.current_stage < PipelineStage.COMPLETED
                and stop_after >= PipelineStage.COMPLETED
            ):
                self._emit(
                    f"Consolidando temas globais com {self._config.topic_organizer_model}..."
                )
                self._hardware_manager.verify_ai_prerequisites(
                    require_whisper=False,
                    require_ollama=True,
                    ollama_host=self._config.ollama_host,
                )
                chunks = self._chunker.load_existing_chunks(workspace.chunks_dir)
                chunk_results: list[ChunkAnalysisResult] = []
                for chunk in chunks:
                    cached = self._text_analyzer.load_cached_chunk_analysis(
                        chunk.chunk_index, workspace.intermediate_json_dir
                    )
                    if cached is None:
                        cached = self._text_analyzer.analyze_chunk(
                            chunk, workspace.intermediate_json_dir
                        )
                    chunk_results.append(cached)

                notes = self._text_analyzer.consolidate_topics(
                    workspace.subject, chunk_results
                )
                self._report_writer.write_report(
                    workspace, notes, state.duration_seconds
                )

                raw_mic = workspace.audio_dir / "raw_mic.wav"
                raw_fone = workspace.audio_dir / "raw_fone.wav"
                if raw_mic.exists() and raw_fone.exists():
                    self._emit("Compactando audio final em conversa_estereo.ogg...")
                    self._media_processor.archive_stereo_opus(
                        raw_mic,
                        raw_fone,
                        workspace.audio_dir / "conversa_estereo.ogg",
                        delete_wavs=not self._config.keep_uncompressed_wavs,
                    )

                state = self._state_store.save(
                    workspace,
                    state.model_copy(
                        update={
                            "current_stage": PipelineStage.COMPLETED,
                            "organizer_model_used": self._config.topic_organizer_model,
                            "last_error": None,
                        }
                    ),
                )
                self._emit(
                    f"Pipeline concluido! Relatorio salvo em: {workspace.final_markdown_path}"
                )

            return workspace
        except Exception as exc:
            self._state_store.save(
                workspace,
                state.model_copy(
                    update={"updated_at": datetime.now(), "last_error": str(exc)}
                ),
            )
            raise
