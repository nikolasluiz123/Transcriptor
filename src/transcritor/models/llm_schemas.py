from pydantic import BaseModel, Field


class ExtractedSubtopic(BaseModel):
    topic_title: str = Field(
        description="Titulo curto e descritivo do assunto tratado neste trecho"
    )
    cleaned_points: list[str] = Field(
        description="Pontos discutidos sem vicios de linguagem oral"
    )
    speakers_involved: list[str] = Field(
        description="Quem levantou ou respondeu os pontos (VOCE, FONE)"
    )
    decisions_or_actions: list[str] = Field(
        default_factory=list, description="Decisoes ou tarefas combinadas"
    )


class ChunkAnalysisResult(BaseModel):
    chunk_index: int
    time_range_label: str
    cleaned_narrative: str = Field(
        description="Texto do trecho reescrito de forma limpa e fiel, sem ruidos de fala"
    )
    subtopics: list[ExtractedSubtopic]


class ConsolidatedTopicGroup(BaseModel):
    group_title: str = Field(description="Nome do tema principal consolidado")
    time_occurrences: list[str] = Field(
        description="Momentos da conversa onde este assunto apareceu"
    )
    synthesis: str = Field(
        description="Texto estruturado e completo unificando tudo que foi dito sobre o tema"
    )
    key_points: list[str]
    decisions: list[str] = Field(default_factory=list)


class FinalOrganizedNotes(BaseModel):
    executive_overview: str = Field(
        description="Visao geral objetiva da conversa em 1 ou 2 paragrafos"
    )
    topic_groups: list[ConsolidatedTopicGroup]
    global_action_items: list[str] = Field(
        default_factory=list, description="Checklist consolidado de pendencias"
    )
    cleaned_chronological_log: list[str] = Field(
        description="Resumo limpo em ordem cronologica por bloco"
    )
