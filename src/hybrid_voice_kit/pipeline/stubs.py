"""Stub stages of the turn loop: no model, no download, no recording (B4).

The five stages of :mod:`hybrid_voice_kit.pipeline.core` have a stand-in here,
so the whole loop can be driven end to end on a machine with no model and no
audio of a person:

* the wake word fires at the start of every input, so the loop always enters
  the stages after it;
* the VAD is an energy gate: it frames the audio and returns the span from the
  first frame above the threshold to the last one, so a pause in the middle is
  part of the slice. A real segmenter replaces it in T21;
* the STT reads the transcript from a ``.txt`` file beside the input wav, with
  the same name, so a test writes what the person "said" as text;
* the decider is a keyword table over the closed intent list: the intent whose
  keywords appear most often wins, a tie goes to the earlier intent of the
  closed list, and a transcript with no keyword is ``other``. A real head
  replaces it in T22;
* the TTS makes a tone whose length follows the text, so a longer reply is
  audible as a longer file without any voice model.

Every factory returns the plain callable that :class:`core.Stages` takes. All
the audio here is synthetic: a tone or silence, never a recording of a person.
"""

from pathlib import Path

import numpy as np

from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER
from hybrid_voice_kit.metrics import normalize_ptbr
from hybrid_voice_kit.pipeline.audio_io import SAMPLE_RATE

TRANSCRIPT_SUFFIX = ".txt"
"""The stub STT reads ``<input stem>.txt``; the suffix replaces the wav one."""

KEYWORD_PROBABILITY = 0.95
"""The confidence the keyword decider gives a transcript it matched."""

OTHER_PROBABILITY = 0.5
"""The confidence of a transcript with no keyword; the route is server either way."""

KEYWORDS = {
    "set_timer": ("timer", "temporizador", "cronometro", "cronômetro", "alarme",
                  "despertador", "lembrete"),
    "play_music": ("musica", "música", "toca", "tocar", "playlist"),
    "order_status": ("pedido", "entrega", "encomenda", "rastreio"),
    "talk_to_support": ("atendente", "atendimento", "suporte", "humano"),
}
"""The keywords of each known intent, with the common unaccented spellings."""

if set(KEYWORDS) != set(INTENT_IDS) - {OTHER}:
    raise RuntimeError("every known intent needs its keyword row")


def wake_stage():
    """Return a wake word that fires on every input."""

    def wake(audio):
        return True

    return wake


def energy_vad(frame_ms=20.0, threshold=0.01):
    """Return a VAD that keeps the span between the first and last loud frame.

    ``threshold`` is an RMS amplitude in the ``[-1, 1]`` scale the audio uses,
    so the default sits well above the rounding noise of a silent 16-bit file
    and well below a tone at a normal level. ``None`` is returned when no frame
    reaches it, which the loop reads as "no speech".
    """
    if not frame_ms > 0.0:
        raise ValueError(f"frame_ms must be more than zero, got {frame_ms}")
    if not threshold >= 0.0:
        raise ValueError(f"threshold must be zero or more, got {threshold}")
    frame = max(1, round(SAMPLE_RATE * frame_ms / 1000.0))

    def vad(audio):
        samples = np.asarray(audio, dtype=np.float32)
        if samples.size == 0:
            return None
        count = samples.size // frame
        if count == 0:
            frames = samples.reshape(1, -1)
        else:
            frames = samples[: count * frame].reshape(count, frame)
        energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        loud = np.flatnonzero(energy >= threshold)
        if loud.size == 0:
            return None
        start = int(loud[0]) * frame
        end = min(samples.size, (int(loud[-1]) + 1) * frame)
        return samples[start:end]

    return vad


def transcript_stage(input_path):
    """Return an STT that reads the transcript from the ``.txt`` beside ``input_path``.

    A missing file, an unreadable one and an empty one raise instead of handing
    the loop an empty transcript, so a test with no ``.txt`` fails where the
    mistake is, naming the file it wanted.
    """
    path = Path(input_path).with_suffix(TRANSCRIPT_SUFFIX)

    def stt(samples):
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{path}: the stub STT reads the transcript from this file, "
                f"named after the input wav with a {TRANSCRIPT_SUFFIX} suffix"
            ) from None
        except (UnicodeDecodeError, OSError) as error:
            raise ValueError(f"{path}: the stub STT could not read it ({error})") from None
        text = text.strip()
        if not text:
            raise ValueError(f"{path}: the stub STT needs a non-empty transcript")
        return text

    return stt


def keyword_decider():
    """Return a decider that labels a transcript by the keywords it holds.

    The text is put through :func:`metrics.normalize_ptbr` first, so case and
    punctuation do not matter. A match returns ``KEYWORD_PROBABILITY``, above
    the CLI's default threshold, and no match returns ``other`` at
    ``OTHER_PROBABILITY``.
    """

    def decide(transcript):
        words = set(normalize_ptbr(transcript).split())
        best_intent = OTHER
        best_hits = 0
        for intent in INTENT_IDS:
            hits = sum(1 for keyword in KEYWORDS.get(intent, ()) if keyword in words)
            if hits > best_hits:
                best_intent, best_hits = intent, hits
        if best_hits == 0:
            return OTHER, OTHER_PROBABILITY
        return best_intent, KEYWORD_PROBABILITY

    return decide


def tone_tts(ms_per_char=40.0, frequency=440.0, amplitude=0.2, fade_ms=5.0):
    """Return a TTS that makes a tone as long as the text is wide.

    The length is ``ms_per_char`` per character of ``text``, so a longer reply
    is a longer file. The 5 ms fade at each end keeps the tone from clicking at
    a speaker, and the samples come back as ``float32`` at 16 kHz.
    """
    if not ms_per_char > 0.0:
        raise ValueError(f"ms_per_char must be more than zero, got {ms_per_char}")
    if not 0.0 < amplitude <= 1.0:
        raise ValueError(f"amplitude must be in (0, 1], got {amplitude}")
    if not fade_ms >= 0.0:
        raise ValueError(f"fade_ms must be zero or more, got {fade_ms}")

    def tts(text):
        characters = max(1, len(text))
        length = round(SAMPLE_RATE * ms_per_char * characters / 1000.0)
        times = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        tone = amplitude * np.sin(2.0 * np.pi * frequency * times)
        fade = min(round(SAMPLE_RATE * fade_ms / 1000.0), length // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]
        return tone.astype(np.float32)

    return tts
