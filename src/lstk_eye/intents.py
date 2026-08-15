"""Voice-intent matching for session commands.

The click alphabet is deliberately tiny; rare commands ("back", "repeat",
"cancel") are spoken. A transcript counts as a command only when it is short -
anything longer is a new question and falls through as None.
"""

import re

_MAX_COMMAND_WORDS = 3

# Keyword phrases per intent, English and Russian. Single words match as whole
# words; multi-word phrases match as contiguous word sequences.
_INTENT_PHRASES: dict[str, tuple[str, ...]] = {
    "next": ("next", "forward", "дальше", "далее", "вперед", "вперёд"),
    "prev": ("back", "previous", "назад"),
    "repeat": ("repeat", "again", "повтори", "повторить", "еще раз", "ещё раз"),
    "cancel": ("cancel", "stop", "done", "exit", "quit", "отмена", "стоп", "хватит", "готово"),
}


def _normalize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into words."""
    cleaned = re.sub(r"[^\w\s]|_", " ", text.lower())
    return cleaned.split()


def match_intent(text: str) -> str | None:
    """Map a transcript to "next"/"prev"/"cancel"/"repeat", or None.

    Utterances longer than three words after normalization are never
    commands - they are treated as new questions.
    """
    words = _normalize(text)
    if not words or len(words) > _MAX_COMMAND_WORDS:
        return None
    joined = f" {' '.join(words)} "
    for intent, phrases in _INTENT_PHRASES.items():
        for phrase in phrases:
            if f" {phrase} " in joined:
                return intent
    return None


def is_calibration_request(text: str) -> bool:
    """A short utterance asking to (re)calibrate starts the calibration flow.

    Substring match on the stem so "calibrate", "calibration", "калибровка"
    and "откалибруй" all trigger; long sentences do not (the wearer would be
    asking ABOUT calibration, not requesting it).
    """
    words = _normalize(text)
    if not words or len(words) > _MAX_COMMAND_WORDS:
        return False
    return any(w.startswith(("calibrat", "калибр", "откалибр")) for w in words)


def normalize_words(text: str) -> list[str]:
    """Public wrapper: lowercase, strip punctuation, split into words. Empty
    result means the utterance carries no content (silence, emoji, noise)."""
    return _normalize(text)


_LOCATE_STEMS = (
    "find", "locate", "where", "point", "show", "track", "highlight",
    "найд", "найти", "где", "покаж", "подсвет", "трек", "укаж",
)


def is_locate_request(text: str) -> bool:
    """Find-this questions route to the direct-pointing pipeline."""
    return any(w.startswith(_LOCATE_STEMS) for w in _normalize(text))


_MAX_MODE_WORDS = 5


def matches_phrase(text: str, phrases: list[str] | tuple[str, ...]) -> bool:
    """Short-utterance phrase match with stem tolerance: every word of a
    phrase must prefix-match a word of the utterance, in order ("защити"
    hits "защитить меня", "protect" hits "protection mode"). Utterances
    longer than five words are questions, not commands."""
    words = _normalize(text)
    if not words or len(words) > _MAX_MODE_WORDS:
        return False
    for phrase in phrases:
        pw = _normalize(phrase)
        if not pw:
            continue
        i = 0
        for w in words:
            if i < len(pw) and w.startswith(pw[i]):
                i += 1
        if i == len(pw):
            return True
    return False
