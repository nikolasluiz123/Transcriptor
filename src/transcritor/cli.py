from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from transcritor.infrastructure.state_store import SessionStateStore
from transcritor.infrastructure.workspace import WorkspaceManager
from transcritor.models.domain import AllowedLLMModel, PipelineConfig, PipelineStage
from transcritor.pipeline.orchestrator import PipelineOrchestrator

app = typer.Typer(
    name="transcritor",
    help="Transcritor e Organizador Local: captura dual-channel, Whisper e Ollama.",
    no_args_is_help=True,
)
console = Console()

StageOption = Literal["transcricao", "chunks", "analise", "completo"]

_STAGE_MAP: dict[str, PipelineStage] = {
    "transcricao": PipelineStage.TRANSCRIBED,
    "chunks": PipelineStage.CHUNKED,
    "analise": PipelineStage.CHUNKS_ANALYZED,
    "completo": PipelineStage.COMPLETED,
}

_STAGE_LABELS: dict[PipelineStage, str] = {
    PipelineStage.CREATED: "CREATED (Aguardando gravacao)",
    PipelineStage.RECORDED: "RECORDED (Audio gravado)",
    PipelineStage.AUDIO_NORMALIZED: "AUDIO_NORMALIZED (16kHz pronto)",
    PipelineStage.TRANSCRIBED: "TRANSCRIBED (Transcricao pronta)",
    PipelineStage.CHUNKED: "CHUNKED (Blocos gerados)",
    PipelineStage.CHUNKS_ANALYZED: "CHUNKS_ANALYZED (Chunks analisados)",
    PipelineStage.COMPLETED: "COMPLETED (Finalizado)",
}


def _build_orchestrator(
    history_dir: Path,
    cleaner_model: AllowedLLMModel,
    organizer_model: AllowedLLMModel,
    keep_wavs: bool,
) -> PipelineOrchestrator:
    config = PipelineConfig(
        base_history_dir=history_dir,
        chunk_cleaner_model=cleaner_model,
        topic_organizer_model=organizer_model,
        keep_uncompressed_wavs=keep_wavs,
    )
    return PipelineOrchestrator(
        config=config,
        on_status=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
    )


@app.command()
def iniciar(
    assunto: Annotated[
        str | None,
        typer.Option("--assunto", "-a", help="Assunto da gravacao/reuniao"),
    ] = None,
    historico_dir: Annotated[
        Path,
        typer.Option("--historico", help="Diretorio base de historico"),
    ] = Path("historico"),
    modelo_limpeza: Annotated[
        AllowedLLMModel,
        typer.Option("--modelo-limpeza", help="Modelo Ollama para limpeza por chunk"),
    ] = "gemma4:12b",
    modelo_organizador: Annotated[
        AllowedLLMModel,
        typer.Option(
            "--modelo-organizador", help="Modelo Ollama para consolidacao global"
        ),
    ] = "gemma4:26b",
    manter_wav: Annotated[
        bool,
        typer.Option("--manter-wav", help="Mantem os arquivos WAV brutos apos concluir"),
    ] = False,
) -> None:
    """Pergunta o assunto, grava microfone + fone e executa todo o pipeline."""
    subject = assunto or Prompt.ask("Assunto da reuniao/conversa")
    console.print(
        Panel.fit(
            f"[bold green]Iniciando sessao completa[/bold green]\n"
            f"Assunto: [bold]{subject}[/bold]\n"
            f"Limpeza: {modelo_limpeza} | Organizacao: {modelo_organizador}",
            title="Transcritor Local",
        )
    )
    orchestrator = _build_orchestrator(
        historico_dir, modelo_limpeza, modelo_organizador, manter_wav
    )
    try:
        workspace = orchestrator.start_new_session(
            subject, stop_after=PipelineStage.COMPLETED
        )
        console.print(
            Panel.fit(
                f"[bold green]Concluido![/bold green]\n"
                f"Notas: [underline]{workspace.final_markdown_path}[/underline]",
                title="Sucesso",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Erro:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def gravar(
    assunto: Annotated[
        str | None,
        typer.Option("--assunto", "-a", help="Assunto da gravacao/reuniao"),
    ] = None,
    historico_dir: Annotated[
        Path,
        typer.Option("--historico", help="Diretorio base de historico"),
    ] = Path("historico"),
) -> None:
    """Apenas grava microfone + fone ate Ctrl+C e salva estado RECORDED (0 MB VRAM)."""
    subject = assunto or Prompt.ask("Assunto da gravacao")
    console.print(
        Panel.fit(
            f"[bold yellow]Modo apenas gravacao[/bold yellow]\n"
            f"Assunto: [bold]{subject}[/bold]\n"
            f"Pressione [bold]Ctrl+C[/bold] para encerrar e salvar.",
            title="Transcritor Local",
        )
    )
    orchestrator = _build_orchestrator(
        historico_dir, "gemma4:12b", "gemma4:26b", keep_wavs=True
    )
    try:
        workspace = orchestrator.start_new_session(
            subject, stop_after=PipelineStage.RECORDED
        )
        console.print(
            f"[bold green]Audio salvo em:[/bold green] {workspace.root_dir}"
        )
    except Exception as exc:
        console.print(f"[bold red]Erro:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def continuar(
    pasta: Annotated[
        Path | None,
        typer.Argument(help="Pasta da sessao a retomar (opcional)"),
    ] = None,
    ate: Annotated[
        StageOption,
        typer.Option("--ate", help="Estagio limite de execucao"),
    ] = "completo",
    historico_dir: Annotated[
        Path,
        typer.Option("--historico", help="Diretorio base de historico"),
    ] = Path("historico"),
    modelo_limpeza: Annotated[
        AllowedLLMModel,
        typer.Option("--modelo-limpeza", help="Modelo Ollama para limpeza por chunk"),
    ] = "gemma4:12b",
    modelo_organizador: Annotated[
        AllowedLLMModel,
        typer.Option(
            "--modelo-organizador", help="Modelo Ollama para consolidacao global"
        ),
    ] = "gemma4:26b",
    manter_wav: Annotated[
        bool,
        typer.Option("--manter-wav", help="Mantem os arquivos WAV brutos apos concluir"),
    ] = False,
) -> None:
    """Retoma uma sessao incompleta a partir do ultimo checkpoint."""
    workspace_mgr = WorkspaceManager(historico_dir)
    state_store = SessionStateStore()

    if pasta is None:
        incomplete = state_store.list_incomplete_sessions(
            workspace_mgr.list_all_workspaces()
        )
        if not incomplete:
            console.print("[green]Nenhuma sessao pendente encontrada.[/green]")
            return

        if len(incomplete) == 1:
            target_ws, target_state = incomplete[0]
            console.print(
                f"Retomando unica sessao pendente: [bold]{target_ws.session_id}[/bold] "
                f"({_STAGE_LABELS.get(target_state.current_stage, str(target_state.current_stage))})"
            )
            pasta = target_ws.root_dir
        else:
            table = Table(title="Sessoes Pendentes")
            table.add_column("#", justify="right", style="cyan")
            table.add_column("Sessao", style="bold")
            table.add_column("Assunto")
            table.add_column("Estagio Atual")
            for idx, (ws, st) in enumerate(incomplete, start=1):
                table.add_row(
                    str(idx),
                    ws.session_id,
                    st.subject,
                    _STAGE_LABELS.get(st.current_stage, str(st.current_stage)),
                )
            console.print(table)
            choice = IntPrompt.ask(
                "Escolha o numero da sessao para retomar",
                default=1,
            )
            if choice < 1 or choice > len(incomplete):
                console.print("[red]Opcao invalida.[/red]")
                raise typer.Exit(code=1)
            pasta = incomplete[choice - 1][0].root_dir

    target_stage = _STAGE_MAP[ate]
    orchestrator = _build_orchestrator(
        historico_dir, modelo_limpeza, modelo_organizador, manter_wav
    )
    try:
        workspace = orchestrator.resume_session(pasta, stop_after=target_stage)
        console.print(
            f"[bold green]Sessao atualizada:[/bold green] {workspace.root_dir}"
        )
    except Exception as exc:
        console.print(f"[bold red]Erro:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def pendentes(
    historico_dir: Annotated[
        Path,
        typer.Option("--historico", help="Diretorio base de historico"),
    ] = Path("historico"),
) -> None:
    """Lista todas as sessoes criadas no historico e seu estagio atual."""
    workspace_mgr = WorkspaceManager(historico_dir)
    state_store = SessionStateStore()
    workspaces = workspace_mgr.list_all_workspaces()

    if not workspaces:
        console.print("[yellow]Nenhuma sessao encontrada no historico.[/yellow]")
        return

    table = Table(title="Historico de Sessoes")
    table.add_column("Sessao", style="bold")
    table.add_column("Assunto")
    table.add_column("Duracao", justify="right")
    table.add_column("Estagio")
    table.add_column("Chunks", justify="right")
    table.add_column("Erro", style="red")

    for ws in workspaces:
        st = state_store.load(ws)
        chunks_info = (
            f"{len(st.analyzed_chunk_indices)}/{st.total_chunks}"
            if st.total_chunks > 0
            else "-"
        )
        duration_str = f"{st.duration_seconds:.0f}s" if st.duration_seconds > 0 else "-"
        stage_label = _STAGE_LABELS.get(st.current_stage, str(st.current_stage))
        table.add_row(
            ws.session_id,
            st.subject,
            duration_str,
            stage_label,
            chunks_info,
            st.last_error or "",
        )

    console.print(table)


@app.command("reprocessar-llm")
def reprocessar_llm(
    pasta: Annotated[
        Path,
        typer.Argument(help="Pasta da sessao cujos chunks serao reprocessados"),
    ],
    historico_dir: Annotated[
        Path,
        typer.Option("--historico", help="Diretorio base de historico"),
    ] = Path("historico"),
    modelo_limpeza: Annotated[
        AllowedLLMModel,
        typer.Option("--modelo-limpeza", help="Modelo Ollama para limpeza por chunk"),
    ] = "gemma4:12b",
    modelo_organizador: Annotated[
        AllowedLLMModel,
        typer.Option(
            "--modelo-organizador", help="Modelo Ollama para consolidacao global"
        ),
    ] = "gemma4:26b",
    manter_wav: Annotated[
        bool,
        typer.Option("--manter-wav", help="Mantem os arquivos WAV brutos apos concluir"),
    ] = False,
) -> None:
    """Reaproveita os chunks ja transcritos para regerar a analise do Ollama."""
    orchestrator = _build_orchestrator(
        historico_dir, modelo_limpeza, modelo_organizador, manter_wav
    )
    try:
        report_path = orchestrator.reprocess_llm_only(pasta)
        console.print(
            f"[bold green]Notas regeradas com sucesso:[/bold green] {report_path}"
        )
    except Exception as exc:
        console.print(f"[bold red]Erro:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
