# video-to-transcription

Extrai áudio de um vídeo com **ffmpeg** e transcreve localmente com **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** (sem enviar áudio para a nuvem).

## Requisitos

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) (macOS: `brew install ffmpeg`)
- Conta opcional no [Hugging Face](https://huggingface.co/) — token **Read** para downloads estáveis (`HF_TOKEN` no `.env`)

## Instalação (produção / clone)

```bash
git clone <teu-repo> && cd video-to-transcription
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

Token Hugging Face (opcional, recomendado):

```bash
cp .env.example .env
# edita .env → HF_TOKEN=...  (https://huggingface.co/settings/tokens)
```

O comando **`transcrever`** fica disponível dentro do venv.

### Sem `pip install -e .` (só desenvolvimento)

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m video_to_transcription --help
```

## Fluxo recomendado (pastas)

```
video-to-transcription/
├── inputs/          ← coloca aqui os vídeos (ignorado pelo git)
├── outputs/         ← transcrições geradas aqui por defeito
├── .env
├── pyproject.toml
├── requirements.txt
└── src/video_to_transcription/
```

1. Copia o vídeo para `inputs/` (ou usa caminho absoluto).
2. Na raiz do repositório:

```bash
transcrever inputs/meu_video.mp4
```

Gera `outputs/meu_video.txt` e remove o WAV intermédio no fim (salvo `--keep-audio`).

### Opções úteis

| Opção | Comportamento |
|--------|----------------|
| *(defeito)* | Saída em `outputs/<nome>.txt` |
| `--out-dir pasta` | Outra pasta de saída |
| `--flat` | `.txt` ao lado do ficheiro de vídeo (fluxo “antigo”) |
| `--model large-v3` | Mais qualidade, mais tempo |
| `--initial-prompt "..."` | Nomes/siglas do domínio para reduzir erratas |
| `--quiet` | Sem barra de progresso |
| `--keep-audio` | Mantém o WAV extraído |

### Qualidade

- **`medium`** (padrão): bom equilíbrio em português.
- **`large-v3`**: melhor para nomes próprios e áudio difícil.

### Performance (Mac / CPU)

- Em macOS, o CPU usa **float32** por defeito (evita aviso float16 do CTranslate2).
- **`--compute-type int8`**: mais rápido, possível ligeira perda de qualidade.

## Estrutura técnica

| Caminho | Função |
|---------|--------|
| `src/video_to_transcription/cli.py` | CLI |
| `src/video_to_transcription/__main__.py` | `python -m video_to_transcription` |
| `pyrightconfig.json` | `extraPaths` → o IDE reconhece o pacote em `src/` |
| `pyproject.toml` | Metadados + entrada `transcrever` |

## Licença

Define uma licença no repositório (ex.: MIT) se for público.
