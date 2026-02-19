import asyncio
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
import onnxruntime as rt
from numpy.typing import NDArray

from .config import MAX_PHONEME_LENGTH, SAMPLE_RATE, EspeakConfig, KoKoroConfig
from .log import log
from .tokenizer import Tokenizer
from .trim import trim as trim_audio


class Kokoro:
    def __init__(
        self,
        model_path: str,
        voices_path: str,
        espeak_config: EspeakConfig | None = None,
        vocab_config: dict | str | None = None,
    ):
        # Show useful information for bug reports
        log.debug(
            f"koko-onnx version {importlib.metadata.version('kokoro-onnx')} on {platform.platform()} {platform.version()}"
        )
        self.config = KoKoroConfig(model_path, voices_path, espeak_config)
        self.config.validate()

        # See list of providers https://github.com/microsoft/onnxruntime/issues/22101#issuecomment-2357667377
        providers: list[str] = ["CPUExecutionProvider"]

        # Check if kokoro-onnx installed with kokoro-onnx[gpu] feature (Windows/Linux)
        gpu_enabled = importlib.util.find_spec("onnxruntime-gpu")
        if gpu_enabled:
            providers = rt.get_available_providers()

        provider_options: list[dict[str, str]] | None = None

        # ONNX_PROVIDER_CONFIG: JSON with "providers" and optional "provider_options"
        # e.g. {"providers": ["OpenVINOExecutionProvider"], "provider_options": [{"device_type": "CPU"}]}
        env_config = os.getenv("ONNX_PROVIDER_CONFIG")
        if env_config:
            try:
                config = json.loads(env_config)
                providers = config.get("providers")
                if not isinstance(providers, list) or not all(
                    isinstance(p, str) for p in providers
                ):
                    raise ValueError(
                        "ONNX_PROVIDER_CONFIG: \"providers\" must be a list of strings"
                    )
                provider_options = config.get("provider_options")
                if provider_options is not None:
                    if not isinstance(provider_options, list) or len(
                        provider_options
                    ) != len(providers):
                        raise ValueError(
                            "ONNX_PROVIDER_CONFIG: \"provider_options\" must be a list "
                            "with same length as \"providers\""
                        )
                    provider_options = [
                        {str(k): str(v) for k, v in (p or {}).items()}
                        for p in provider_options
                    ]
                else:
                    provider_options = [{}] * len(providers)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"ONNX_PROVIDER_CONFIG: invalid JSON: {e}"
                ) from e
        else:
            # ONNX_PROVIDER: single provider name (legacy)
            env_provider = os.getenv("ONNX_PROVIDER")
            if env_provider:
                providers = [env_provider]

        log.debug(f"Providers: {providers}")
        if provider_options is not None:
            self.sess = rt.InferenceSession(
                model_path,
                providers=providers,
                provider_options=provider_options,
            )
        else:
            self.sess = rt.InferenceSession(model_path, providers=providers)
        self.voices: np.ndarray = np.load(voices_path)

        vocab = self._load_vocab(vocab_config)
        self.tokenizer = Tokenizer(espeak_config, vocab=vocab)

    @classmethod
    def from_session(
        cls,
        session: rt.InferenceSession,
        voices_path: str,
        espeak_config: EspeakConfig | None = None,
        vocab_config: dict | str | None = None,
    ):
        instance = cls.__new__(cls)
        instance.sess = session
        instance.config = KoKoroConfig(session._model_path, voices_path, espeak_config)
        instance.config.validate()
        instance.voices = np.load(voices_path)

        vocab = instance._load_vocab(vocab_config)
        instance.tokenizer = Tokenizer(espeak_config, vocab=vocab)
        return instance

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        model_filename: str,
        *,
        voices_filename: str | None = None,
        voices_subdir: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        espeak_config: EspeakConfig | None = None,
        vocab_config: dict | str | None = None,
    ):
        """Load Kokoro from a Hugging Face Hub repo (e.g. onnx-community/Kokoro-82M-v1.0-ONNX).

        Requires the optional dependency: pip install kokoro-onnx[hf]

        Provide exactly one of voices_filename or voices_subdir:
        - voices_filename: path to a single voices file in the repo (e.g. \"voices-v1.0.bin\").
        - voices_subdir: folder of per-voice .bin files; they are downloaded and assembled
          into one npz (e.g. \"voices\" for onnx-community layout).

        Example:
            kokoro = Kokoro.from_pretrained(
                \"onnx-community/Kokoro-82M-v1.0-ONNX\",
                model_filename=\"onnx/model.onnx\",
                voices_subdir=\"voices\",
            )
        """
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except ImportError as e:
            raise ImportError(
                "Loading from Hugging Face Hub requires the optional dependency huggingface_hub. "
                "Install it with: pip install kokoro-onnx[hf]"
            ) from e

        if (voices_filename is None) == (voices_subdir is None):
            raise ValueError(
                "Provide exactly one of voices_filename or voices_subdir."
            )

        kwargs = {"revision": revision, "cache_dir": cache_dir}
        model_path = hf_hub_download(
            repo_id=repo_id, filename=model_filename, **kwargs
        )

        if voices_filename is not None:
            voices_path = hf_hub_download(
                repo_id=repo_id, filename=voices_filename, **kwargs
            )
        else:
            api = HfApi()
            files = api.list_repo_files(repo_id=repo_id, revision=revision)
            prefix = voices_subdir.rstrip("/") + "/"
            voice_files = [
                f for f in files
                if f.startswith(prefix) and f.endswith(".bin")
            ]
            if not voice_files:
                raise FileNotFoundError(
                    f"No .bin files found under {prefix} in {repo_id}"
                )

            cache_base = Path(
                cache_dir
                or os.environ.get(
                    "HF_HUB_CACHE",
                    os.path.expanduser("~/.cache/huggingface/hub"),
                )
            )
            safe_repo = repo_id.replace("/", "--")
            rev = revision or "main"
            assembled_dir = cache_base / "kokoro_assembled_voices" / safe_repo / rev
            assembled_path = assembled_dir / "voices.npz"
            assembled_dir.mkdir(parents=True, exist_ok=True)

            if not assembled_path.exists():
                voices_dict: dict[str, NDArray[np.float32]] = {}
                for rel_path in sorted(voice_files):
                    path = hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_path,
                        **kwargs,
                    )
                    stem = Path(rel_path).stem
                    arr = np.fromfile(path, dtype=np.float32).reshape(-1, 1, 256)
                    voices_dict[stem] = arr
                np.savez(assembled_path, **voices_dict)
            voices_path = str(assembled_path)

        return cls(
            model_path=model_path,
            voices_path=voices_path,
            espeak_config=espeak_config,
            vocab_config=vocab_config,
        )

    def _load_vocab(self, vocab_config: dict | str | None) -> dict:
        """Load vocabulary from config file or dictionary.

        Args:
            vocab_config: Path to vocab config file or dictionary containing vocab.

        Returns:
            Loaded vocabulary dictionary or empty dictionary if no config provided.
        """

        if isinstance(vocab_config, str):
            with open(vocab_config, encoding="utf-8") as fp:
                config = json.load(fp)
                return config["vocab"]
        if isinstance(vocab_config, dict):
            return vocab_config["vocab"]
        return {}

    def _create_audio(
        self, phonemes: str, voice: NDArray[np.float32], speed: float
    ) -> tuple[NDArray[np.float32], int]:
        log.debug(f"Phonemes: {phonemes}")
        if len(phonemes) > MAX_PHONEME_LENGTH:
            log.warning(
                f"Phonemes are too long, truncating to {MAX_PHONEME_LENGTH} phonemes"
            )
        phonemes = phonemes[:MAX_PHONEME_LENGTH]
        start_t = time.time()
        tokens = np.array(self.tokenizer.tokenize(phonemes), dtype=np.int64)
        assert len(tokens) <= MAX_PHONEME_LENGTH, (
            f"Context length is {MAX_PHONEME_LENGTH}, but leave room for the pad token 0 at the start & end"
        )

        voice = voice[len(tokens)]
        tokens = [[0, *tokens, 0]]
        if "input_ids" in [i.name for i in self.sess.get_inputs()]:
            # Newer export versions (incl. onnx-community: speed is float)
            inputs = {
                "input_ids": tokens,
                "style": np.array(voice, dtype=np.float32),
                "speed": np.array([speed], dtype=np.float32),
            }
        else:
            inputs = {
                "tokens": tokens,
                "style": voice,
                "speed": np.ones(1, dtype=np.float32) * speed,
            }

        audio = self.sess.run(None, inputs)[0]
        audio_duration = len(audio) / SAMPLE_RATE
        create_duration = time.time() - start_t
        rtf = create_duration / audio_duration
        log.debug(
            f"Created audio in length of {audio_duration:.2f}s for {len(phonemes)} phonemes in {create_duration:.2f}s (RTF: {rtf:.2f}"
        )
        return audio, SAMPLE_RATE

    def get_voice_style(self, name: str) -> NDArray[np.float32]:
        return self.voices[name]

    def _split_phonemes(self, phonemes: str) -> list[str]:
        """
        Split phonemes into batches of MAX_PHONEME_LENGTH
        Prefer splitting at punctuation marks.
        """
        # Regular expression to split by punctuation and keep them
        words = re.split(r"([.,!?;])", phonemes)
        batched_phoenemes: list[str] = []
        current_batch = ""

        for part in words:
            # Remove leading/trailing whitespace
            part = part.strip()

            if part:
                # If adding the part exceeds the max length, split into a new batch
                # TODO: make it more accurate
                if len(current_batch) + len(part) + 1 >= MAX_PHONEME_LENGTH:
                    batched_phoenemes.append(current_batch.strip())
                    current_batch = part
                else:
                    if part in ".,!?;":
                        current_batch += part
                    else:
                        if current_batch:
                            current_batch += " "
                        current_batch += part

        # Append the last batch if it contains any phonemes
        if current_batch:
            batched_phoenemes.append(current_batch.strip())

        return batched_phoenemes

    def create(
        self,
        text: str,
        voice: str | NDArray[np.float32],
        speed: float = 1.0,
        lang: str = "en-us",
        is_phonemes: bool = False,
        trim: bool = True,
    ) -> tuple[NDArray[np.float32], int]:
        """
        Create audio from text using the specified voice and speed.
        """
        assert speed >= 0.5 and speed <= 2.0, "Speed should be between 0.5 and 2.0"

        if isinstance(voice, str):
            assert voice in self.voices, f"Voice {voice} not found in available voices"
            voice = self.get_voice_style(voice)

        start_t = time.time()
        if is_phonemes:
            phonemes = text
        else:
            phonemes = self.tokenizer.phonemize(text, lang)
        # Create batches of phonemes by splitting spaces to MAX_PHONEME_LENGTH
        batched_phoenemes = self._split_phonemes(phonemes)

        audio = []
        log.debug(
            f"Creating audio for {len(batched_phoenemes)} batches for {len(phonemes)} phonemes"
        )
        for phonemes in batched_phoenemes:
            audio_part, _ = self._create_audio(phonemes, voice, speed)
            if trim:
                # Trim leading and trailing silence for a more natural sound concatenation
                # (initial ~2s, subsequent ~0.02s)
                audio_part, _ = trim_audio(audio_part)
            audio.append(audio_part)
        audio = np.concatenate(audio)
        log.debug(f"Created audio in {time.time() - start_t:.2f}s")
        return audio, SAMPLE_RATE

    async def create_stream(
        self,
        text: str,
        voice: str | NDArray[np.float32],
        speed: float = 1.0,
        lang: str = "en-us",
        is_phonemes: bool = False,
        trim: bool = True,
    ) -> AsyncGenerator[tuple[NDArray[np.float32], int], None]:
        """
        Stream audio creation asynchronously in the background, yielding chunks as they are processed.
        """
        assert speed >= 0.5 and speed <= 2.0, "Speed should be between 0.5 and 2.0"

        if isinstance(voice, str):
            assert voice in self.voices, f"Voice {voice} not found in available voices"
            voice = self.get_voice_style(voice)

        if is_phonemes:
            phonemes = text
        else:
            phonemes = self.tokenizer.phonemize(text, lang)

        batched_phonemes = self._split_phonemes(phonemes)
        queue: asyncio.Queue[tuple[NDArray[np.float32], int] | None] = asyncio.Queue()

        async def process_batches():
            """Process phoneme batches in the background."""
            for i, phonemes in enumerate(batched_phonemes):
                loop = asyncio.get_event_loop()
                # Execute in separate thread since it's blocking operation
                audio_part, sample_rate = await loop.run_in_executor(
                    None, self._create_audio, phonemes, voice, speed
                )
                if trim:
                    # Trim leading and trailing silence for a more natural sound concatenation
                    # (initial ~2s, subsequent ~0.02s)
                    audio_part, _ = trim_audio(audio_part)
                log.debug(f"Processed chunk {i} of stream")
                await queue.put((audio_part, sample_rate))
            await queue.put(None)  # Signal the end of the stream

        # Start processing in the background
        asyncio.create_task(process_batches())

        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk

    def get_voices(self) -> list[str]:
        return list(sorted(self.voices.keys()))
