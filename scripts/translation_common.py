"""Shared, dependency-light helpers for the private translation experiment."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata


DIRECTIONS = {
    "fa_to_glk": ("pes_Arab", "glk_Arab"),
    "glk_to_fa": ("glk_Arab", "pes_Arab"),
}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def lexical_key(value):
    """Aggressive comparison for suggestions only; never rewrites poem text.

    Copied verbatim from the poem pipeline's `audit_dataset.lexical_key` when the Telegram
    collection project moved to ../gilaki_telegram. It is duplicated rather than imported
    because the translation experiments must not depend on the collection pipeline -- but the
    two copies have to agree exactly, since this function decides which poems count as the
    same family and therefore what is allowed to sit on opposite sides of a train/test split.
    `tests/test_translation_data.py` pins its output on a fixture for that reason.
    """
    value = unicodedata.normalize("NFKD", value).translate(str.maketrans("يك",
                                                                        "یک"))
    return "".join(character for character in value if character.isalnum())


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def exact_text_key(text):
    # Comparison only: never erase meaningful punctuation, vowels or joiners.
    return " ".join(unicodedata.normalize("NFC", text).split())


def directional_examples(pair):
    for direction, (source_lang, target_lang) in DIRECTIONS.items():
        source, target = (pair["fa"], pair["glk"]) if direction == "fa_to_glk" else (pair["glk"], pair["fa"])
        yield {
            "id": pair["id"] + ":" + direction,
            "pair_id": pair["id"], "poem_id": pair.get("poem_id"),
            "family_id": pair.get("family_id"), "kind": pair.get("kind", "benchmark"),
            "direction": direction, "source_lang": source_lang, "target_lang": target_lang,
            "source": source, "target": target,
        }


def check_direction_balance(examples):
    counts = Counter(example["direction"] for example in examples)
    pairs = {}
    for example in examples:
        if example["direction"] not in DIRECTIONS:
            raise ValueError("Unknown translation direction")
        expected = DIRECTIONS[example["direction"]]
        if (example["source_lang"], example["target_lang"]) != expected:
            raise ValueError("Source/target language tags disagree with direction")
        directions = pairs.setdefault(example["pair_id"], set())
        if example["direction"] in directions:
            raise ValueError("Repeated direction for a pair")
        directions.add(example["direction"])
    if any(value != set(DIRECTIONS) for value in pairs.values()):
        raise ValueError("A pair is missing one translation direction")
    return dict(counts)
