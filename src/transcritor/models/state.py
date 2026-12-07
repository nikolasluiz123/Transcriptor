from datetime import datetime
from pydantic import BaseModel, Field

from transcritor.models.domain import AllowedLLMModel, PipelineStage


class SessionState(BaseModel):
    session_id: str
    subject: str
    created_at: datetime
    updated_at: datetime
    current_stage: PipelineStage = PipelineStage.CREATED
    duration_seconds: float = 0.0
    mic_sample_rate: int | None = None
    headphone_sample_rate: int | None = None
    mic_device_name: str | None = None
    headphone_device_name: str | None = None
    mic_transcribed: bool = False
    headphone_transcribed: bool = False
    total_chunks: int = 0
    analyzed_chunk_indices: list[int] = Field(default_factory=list)
    cleaner_model_used: AllowedLLMModel = "gemma4:12b"
    organizer_model_used: AllowedLLMModel = "gemma4:26b"
    last_error: str | None = None
