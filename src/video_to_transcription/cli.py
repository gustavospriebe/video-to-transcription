#!/usr/bin/env python3
"""
Extrai áudio de um vídeo com ffmpeg e transcreve com faster-whisper (local).

Download do modelo usa o Hugging Face Hub. Coloca HF_TOKEN num ficheiro `.env`
na raiz do repositório (como no Node: cp .env.example .env). Token "read":
https://huggingface.co/settings/tokens — ou `huggingface-cli login` uma vez.

Exemplo (após `pip install -e .`):
  transcrever inputs/reuniao.mp4
  transcrever /caminho/absoluto/ficheiro.mp4 --flat
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from faster_whisper import WhisperModel


def repo_root() -> Path:
    """Raiz do repo (onde ficam README, .env, requirements)."""
    return Path(__file__).resolve().parents[2]


def load_env() -> None:
    load_dotenv(repo_root() / ".env")
    # Projecto clonado: .env na raiz. Correr a partir de outro cwd: .env local tem prioridade.
    load_dotenv(Path.cwd() / ".env", override=True)


def huggingface_auth_token() -> str | bool | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    if env_tok:
        return env_tok
    return True


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        print(
            "ffmpeg não encontrado no PATH. Instale com: brew install ffmpeg (macOS)",
            file=sys.stderr,
        )
        sys.exit(1)


def media_duration_seconds(path: str | Path) -> float | None:
    if shutil.which("ffprobe") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return float(proc.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return None


def format_hms(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}min {sec:02d}s"
    if m:
        return f"{m}min {sec:02d}s"
    return f"{sec}s"


def compute_type_for_platform(user_value: str) -> str:
    if user_value != "default":
        return user_value
    if sys.platform == "darwin":
        return "float32"
    return "default"


def extract_audio(video_path: str, audio_path: str) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        audio_path,
    ]
    subprocess.run(cmd, check=True)


def transcribe(
    audio_path: str,
    model_size: str,
    language: str | None,
    output_txt: str,
    device: str,
    compute_type: str,
    use_auth_token: str | bool | None,
    *,
    log_progress: bool,
    verbose: bool,
    initial_prompt: str | None,
) -> float:
    if verbose:
        print(
            f"Carregando modelo «{model_size}» (pode demorar na primeira vez)...",
            flush=True,
        )
    t0 = time.perf_counter()
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        use_auth_token=use_auth_token,
    )
    if verbose:
        print(
            "Transcrevendo (barra = posição no áudio; não é tempo restante exato).",
            flush=True,
        )

    segments, info = model.transcribe(
        audio_path,
        language=language,
        vad_filter=True,
        log_progress=log_progress,
        initial_prompt=initial_prompt,
    )

    with open(output_txt, "w", encoding="utf-8") as f:
        for seg in segments:
            line = f"[{seg.start:.2f}s -> {seg.end:.2f}s] {seg.text.strip()}\n"
            f.write(line)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"Idioma detectado: {info.language} "
            f"(prob={info.language_probability:.2f})"
        )
        print(
            f"Duração do áudio processado: {format_hms(info.duration)} "
            f"(~{info.duration:.0f}s)"
        )
        if info.duration_after_vad != info.duration:
            print(
                f"Após VAD (só fala): {format_hms(info.duration_after_vad)} "
                f"(~{info.duration_after_vad:.0f}s)"
            )
        print(
            f"Tempo de processamento: {format_hms(elapsed)} (~{elapsed:.0f}s)"
        )
        print(f"Transcrição salva em: {output_txt}")
    return elapsed


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description="Extrai áudio de vídeo com ffmpeg e transcreve com faster-whisper."
    )
    parser.add_argument("video", help="Caminho do vídeo de entrada")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Grava o .txt ao lado do vídeo (e WAV em cwd se for o default). Ignora --out-dir.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help=(
            "Pasta para .txt e WAV temporário (relativa ao diretório atual). "
            "Por defeito: outputs/. Ignorado se --flat."
        ),
    )
    parser.add_argument(
        "--audio-out",
        default="audio.wav",
        help="Nome do WAV temporário (relativo a --out-dir quando aplicável)",
    )
    parser.add_argument(
        "--text-out",
        default=None,
        help="Saída em texto (padrão: <vídeo>.txt ou --out-dir/<stem>.txt)",
    )
    parser.add_argument(
        "--model",
        default="medium",
        help="tiny, base, small, medium, large-v2, large-v3, etc.",
    )
    parser.add_argument(
        "--language",
        default="pt",
        help='Código ISO (ex: pt, en) ou "auto" para detectar',
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help=(
            "Texto opcional para orientar termos raros (nomes próprios, siglas do domínio). "
            "Ajuda em reuniões técnicas / produto."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='cpu, cuda ou auto (escolhe GPU CUDA se disponível)',
    )
    parser.add_argument(
        "--compute-type",
        default="default",
        help=(
            "int8, float16, float32, default. Em macOS, default→float32 "
            "(evita aviso fp16 no CPU)"
        ),
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Não apaga o WAV após transcrever",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Sem barra de progresso nem mensagens extra",
    )
    args = parser.parse_args()

    language = None if args.language.lower() == "auto" else args.language

    video_path = Path(args.video)
    stem = video_path.stem

    if args.flat:
        if args.text_out is not None:
            text_out = args.text_out
        else:
            text_out = str(video_path.with_suffix(".txt"))
        if args.audio_out == "audio.wav":
            audio_out = str(Path.cwd() / "audio.wav")
        else:
            audio_out = str(Path(args.audio_out).expanduser().resolve())
    else:
        out_dir = Path(args.out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.text_out is not None:
            text_out = args.text_out
        else:
            text_out = str(out_dir / f"{stem}.txt")

        if args.audio_out == "audio.wav":
            audio_out = str(out_dir / f"{stem}.wav")
        else:
            ao = Path(args.audio_out)
            audio_out = str(
                ao.resolve() if ao.is_absolute() else (out_dir / ao).resolve()
            )

    ensure_ffmpeg()

    vid_dur = media_duration_seconds(args.video)
    if not args.quiet and vid_dur is not None:
        print(
            f"Vídeo: {format_hms(vid_dur)} (~{vid_dur:.0f}s) → {audio_out}",
            flush=True,
        )
    elif not args.quiet:
        print(f"Extraindo áudio → {audio_out} …", flush=True)

    t_extract = time.perf_counter()
    extract_audio(args.video, audio_out)
    extract_sec = time.perf_counter() - t_extract

    aud_dur = media_duration_seconds(audio_out)
    if not args.quiet:
        line = f"Áudio extraído em {extract_sec:.1f}s."
        if aud_dur is not None:
            line += f" Duração WAV: {format_hms(aud_dur)}."
        print(line, flush=True)

    effective_ct = compute_type_for_platform(args.compute_type)
    if not args.quiet and effective_ct != args.compute_type:
        print(
            f"compute_type efetivo: {effective_ct} (ajuste para este sistema).",
            flush=True,
        )

    try:
        transcribe(
            audio_out,
            args.model,
            language,
            text_out,
            device=args.device,
            compute_type=effective_ct,
            use_auth_token=huggingface_auth_token(),
            log_progress=not args.quiet,
            verbose=not args.quiet,
            initial_prompt=args.initial_prompt,
        )
    finally:
        if not args.keep_audio:
            p = Path(audio_out)
            if p.is_file():
                p.unlink()


if __name__ == "__main__":
    main()
