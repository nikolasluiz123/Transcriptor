import gc
import importlib.util
import os
import shutil
from pathlib import Path
from typing import Any


class HardwareResourceManager:
    """Prepara ambiente de audio, DLLs CUDA no Windows, Ollama e liberacao de VRAM."""

    def __init__(self) -> None:
        self._dll_handles: list[Any] = []
        self._cuda_registered: bool = False

    def register_cuda_dll_directories(self) -> list[Path]:
        if self._cuda_registered:
            return []

        registered_dirs: list[Path] = []
        candidate_packages = ("nvidia.cublas", "nvidia.cudnn")

        for pkg_name in candidate_packages:
            spec = importlib.util.find_spec(pkg_name)
            if spec is None:
                continue

            search_locations = spec.submodule_search_locations or []
            for loc in search_locations:
                bin_dir = Path(loc) / "bin"
                if bin_dir.is_dir():
                    if hasattr(os, "add_dll_directory"):
                        handle = os.add_dll_directory(str(bin_dir))
                        self._dll_handles.append(handle)
                    current_path = os.environ.get("PATH", "")
                    if str(bin_dir) not in current_path:
                        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}"
                    registered_dirs.append(bin_dir)

        self._cuda_registered = True
        return registered_dirs

    def verify_audio_prerequisites(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "FFmpeg nao encontrado no PATH do sistema. "
                "Instale o FFmpeg e adicione o diretorio bin ao PATH."
            )

        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise RuntimeError(
                "PyAudioWPatch nao esta instalado no ambiente."
            ) from exc

        pa = pyaudio.PyAudio()
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_input_idx = int(wasapi_info.get("defaultInputDevice", -1))
            default_output_idx = int(wasapi_info.get("defaultOutputDevice", -1))
            if default_input_idx < 0:
                raise RuntimeError("Nenhum microfone padrao WASAPI encontrado.")
            if default_output_idx < 0:
                raise RuntimeError(
                    "Nenhum dispositivo de saida (fone) padrao WASAPI encontrado."
                )
        finally:
            pa.terminate()

    def verify_ai_prerequisites(
        self,
        require_whisper: bool = True,
        require_ollama: bool = True,
        ollama_host: str = "http://localhost:11434",
    ) -> None:
        if require_whisper:
            self.register_cuda_dll_directories()
            try:
                import ctranslate2  # noqa: F401
                import faster_whisper  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Dependencias do Whisper (faster-whisper / ctranslate2) indisponiveis."
                ) from exc

        if require_ollama:
            try:
                import ollama
            except ImportError as exc:
                raise RuntimeError("SDK 'ollama' nao esta instalado.") from exc

            try:
                client = ollama.Client(host=ollama_host)
                client.list()
            except Exception as exc:
                raise RuntimeError(
                    f"Nao foi possivel conectar ao servidor Ollama em {ollama_host}. "
                    "Verifique se o Ollama esta em execucao."
                ) from exc

    def release_vram(self) -> None:
        gc.collect()
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
