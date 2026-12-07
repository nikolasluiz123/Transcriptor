# Transcritor e Organizador Local

Ferramenta CLI em Python (CPython 3.14, Windows) para captura simultânea de áudio (Microfone + WASAPI Loopback do fone), transcrição local com `faster-whisper`, fatiamento em blocos menores e organização temática via Ollama (`gemma4:12b` e `gemma4:26b`), com suporte a execução modular e retomada por checkpoints.

## Requisitos

- Windows com **CPython 3.14** (build padrão 64-bit com GIL)
- **FFmpeg** instalado e disponível no `PATH`
- **Ollama** instalado e rodando localmente (`http://localhost:11434`) com os modelos:
  - `gemma4:12b`
  - `gemma4:26b`

## Instalação

```powershell
pip install -e .
```

## Comandos da CLI

- `transcritor iniciar` — Pergunta o assunto, grava microfone + fone até `Ctrl+C` e executa todo o pipeline até `notas_organizadas.md`.
- `transcritor gravar` — Pergunta o assunto, grava microfone + fone até `Ctrl+C`, salva o estado como `RECORDED` e encerra sem consumir VRAM.
- `transcritor continuar [PASTA]` — Retoma uma sessão incompleta a partir do último estágio concluído (opcionalmente até um estágio limite com `--ate`).
- `transcritor pendentes` — Lista todas as sessões no diretório `historico/` e seu estágio atual.
- `transcritor reprocessar-llm <PASTA>` — Reprocessa apenas as etapas de análise e consolidação do Ollama a partir dos `chunks/` já gerados.
