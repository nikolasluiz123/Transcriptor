from transcritor.models.domain import AllowedLLMModel, PipelineConfig

__all__ = ["AllowedLLMModel", "PipelineConfig", "get_default_config"]


def get_default_config() -> PipelineConfig:
    """Retorna a configuracao padrao do pipeline."""
    return PipelineConfig()
