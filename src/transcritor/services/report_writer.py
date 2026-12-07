import os
from pathlib import Path

from transcritor.models.domain import SessionWorkspace
from transcritor.models.llm_schemas import FinalOrganizedNotes
from transcritor.services.timeline_merger import format_timestamp


class MarkdownReportWriter:
    """Gera o documento final notas_organizadas.md a partir de FinalOrganizedNotes."""

    def write_report(
        self,
        workspace: SessionWorkspace,
        notes: FinalOrganizedNotes,
        duration_sec: float,
    ) -> Path:
        lines: list[str] = [
            f"# {workspace.subject}",
            "",
            f"- **Sessão:** `{workspace.session_id}`",
            f"- **Data:** {workspace.created_at:%Y-%m-%d %H:%M}",
            f"- **Duração:** {format_timestamp(duration_sec)}",
            "",
            "## Visão Geral Executiva",
            "",
            notes.executive_overview.strip(),
            "",
            "## Temas Consolidados",
            "",
        ]

        if not notes.topic_groups:
            lines.append("_Nenhum grupo temático identificado._")
            lines.append("")
        else:
            for idx, group in enumerate(notes.topic_groups, start=1):
                lines.append(f"### {idx}. {group.group_title}")
                lines.append("")
                if group.time_occurrences:
                    occurrences = ", ".join(group.time_occurrences)
                    lines.append(f"**Ocorrências:** {occurrences}")
                    lines.append("")
                lines.append(group.synthesis.strip())
                lines.append("")
                if group.key_points:
                    lines.append("**Pontos-chave:**")
                    for point in group.key_points:
                        lines.append(f"- {point}")
                    lines.append("")
                if group.decisions:
                    lines.append("**Decisões:**")
                    for decision in group.decisions:
                        lines.append(f"- {decision}")
                    lines.append("")

        lines.append("## Pendências e Próximos Passos")
        lines.append("")
        if notes.global_action_items:
            for item in notes.global_action_items:
                lines.append(f"- [ ] {item}")
        else:
            lines.append("_Nenhuma pendência registrada._")
        lines.append("")

        lines.append("## Registro Cronológico Limpo")
        lines.append("")
        if notes.cleaned_chronological_log:
            for entry in notes.cleaned_chronological_log:
                lines.append(f"- {entry}")
        else:
            lines.append("_Sem registros cronológicos._")
        lines.append("")

        output_path = workspace.final_markdown_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.name}.tmp")
        content = "\n".join(lines)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, output_path)
        return output_path
