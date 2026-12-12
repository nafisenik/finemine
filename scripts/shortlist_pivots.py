"""The audit's shortlist languages and the pivot languages worth pairing each one with.

Both corpus builders need the same two answers: which languages are in scope, and which
other languages are useful sources to translate from. Keeping that in one place means the
evaluation set and the baseline training set cover exactly the same pairs and stay
comparable.

Pivots are not enumerated up front. Enumerating them from article cover or genealogy alone
gets Gilaki wrong: the greedy cover gives Persian only +134 items once English and
Mazandarani are in, and Glottolog puts Kurdish closer to Gilaki than Persian is, because
both are Northwestern Iranian while Persian is Southwestern. Yet Persian is the language
Gilaki speakers actually live alongside and the one PARME publishes Gilaki against, so any
rule built on descent or overlap would drop the most useful pivot it has.

So instead the corpus builders take whatever pivot each source actually attests -- PARME
offers English and Persian, xSID offers English and German -- and this module decides
whether to keep it. A pivot is acceptable when it is:

* English, the pivot every benchmark provides;
* a high-resource language, since a usable model can be built or already exists for it;
* another shortlist language, because those under-served-to-under-served directions are
  what this work is about (Gilaki and Mazandarani being the motivating case);
* or genealogically related, sharing at least two nodes of Glottolog classification.

Everything else is rejected, which is what removes Tatoeba's long tail of pairs between two
unrelated small languages (``gsw-ido``, ``avk-bzt``, ``bar-dtp``) and the bot-stub artefacts
in the cover data -- Cebuano and Swahili share tens of thousands of articles with Piedmontese
only because all three carry the same generated geographic stubs.

``structural_pivots`` still proposes a starting set, because OPUS has to be queried for
explicit language pairs rather than browsed; the attested pivots from the evaluation build
are unioned into it so that the baseline covers the same directions as the test set.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "lang_audit"

# Partners reached only through bot-generated stub articles. Kept as an explicit record of
# what the family test already removes, so a reader can see the failure mode it guards
# against rather than having to rediscover it.
KNOWN_STUB_PARTNERS = ("ceb", "sw", "te", "sv", "war", "nn", "uz")


def latest_release(root: Path = DIST) -> Path:
    """The most recent audit release directory."""
    candidates = sorted(p for p in root.glob("finewiki_audit_*") if (p / "languages.jsonl").exists())
    if not candidates:
        raise FileNotFoundError(f"no audit release under {root}")
    return candidates[-1]


def load_rows(release: Path | None = None) -> dict:
    release = release or latest_release()
    rows = {}
    with (release / "languages.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["finewiki_config"]] = row
    return rows


def shortlist_configs(rows: dict) -> list[str]:
    """Configs passing every gate, in opportunity order.

    Recomputed from the row state rather than read from ``shortlist.json`` so that the two
    can be compared: if they disagree, one of them is stale.
    """
    selected = [
        row for row in rows.values()
        if not row["has_commercial_mt"]
        and row["evaluation_evidence"] != "none"
        and row["meets_article_threshold"]
        and not row["training_data_saturated"]
        and not row["excluded_from_ranking_reason"]
    ]
    selected.sort(key=lambda row: row["opportunity_rank"])
    return [row["finewiki_config"] for row in selected]


# A pivot sharing at least this many Glottolog classification nodes with the target counts
# as related. Two is deliberately shallow: absolute depth is not comparable across the tree
# (Volapuk sits 2 nodes deep, Dagbani 15), so a stricter constant would silently exclude
# whole families rather than distant pivots.
RELATED_PATH_NODES = 2

# How many of the closest high-resource relatives to propose. Four is what it takes to
# reach Persian for Gilaki, which sits behind Kurdish and Tajik in Glottolog's tree.
MAX_RELATED_PIVOTS = 4


def shared_classification_nodes(left: str, right: str, rows: dict) -> int:
    """Length of the common root-to-node prefix of two languages' Glottolog paths."""
    first = (rows.get(left) or {}).get("classification_path") or []
    second = (rows.get(right) or {}).get("classification_path") or []
    shared = 0
    for a, b in zip(first, second):
        if a != b:
            break
        shared += 1
    return shared


def iso_to_config(rows: dict) -> dict:
    """Reverse index from ISO 639-3 code to FineWiki config, for matching source files."""
    out = {}
    for config, row in rows.items():
        if row.get("iso639_3"):
            out.setdefault(row["iso639_3"], config)
    return out


def acceptable_pivot(target: str, pivot: str, rows: dict) -> tuple[bool, str | None]:
    """Whether ``pivot`` is a direction worth keeping for ``target``, and why."""
    if not pivot or pivot == target:
        return False, None
    if pivot not in rows:
        return False, None
    if pivot == "en":
        return True, "English is the pivot every benchmark provides"
    if rows[pivot]["is_high_resource_anchor"]:
        return True, "high-resource language"
    if pivot in shortlist_configs(rows):
        return True, "shortlist language: an under-served-to-under-served direction"
    nodes = shared_classification_nodes(target, pivot, rows)
    if nodes >= RELATED_PATH_NODES:
        return True, f"genealogically related ({nodes} shared classification nodes)"
    return False, None


def structural_pivots(config: str, rows: dict) -> dict:
    """Starting pivot set for a language, used where pairs must be requested explicitly."""
    row = rows[config]
    anchors = {c for c, r in rows.items() if r["is_high_resource_anchor"]}
    shortlist = set(shortlist_configs(rows))

    reasons: dict[str, list[str]] = {}

    def keep(code: str, reason: str) -> None:
        if not code or code == config or code not in rows:
            return
        # Simple English is English, so it would duplicate the 'en' pivot under a second name.
        if rows[code].get("excluded_from_ranking_reason"):
            return
        reasons.setdefault(code, [])
        if reason not in reasons[code]:
            reasons[code].append(reason)

    keep("en", "English is the pivot every benchmark provides")

    for partner in row.get("coverage_material_partners") or []:
        if partner in anchors and shared_classification_nodes(config, partner, rows) >= RELATED_PATH_NODES:
            keep(partner, "high-resource relative contributing material article cover")
        elif partner in shortlist:
            keep(partner, "shortlist language contributing material article cover")

    keep(row.get("closest_related_high_resource_language"), "closest related high-resource language")

    # The high-resource relatives that share the most classification, whether or not they
    # show up in the cover analysis. This is what reaches Persian for Gilaki and Urdu for
    # Saraiki, both of which the cover analysis drops.
    #
    # Bounded by count rather than by depth, because depth is not comparable across the
    # tree. A depth window wide enough to reach Persian for Gilaki (8 nodes down to 5) pulls
    # in a dozen Romance languages for Neapolitan, where the same window spans the whole
    # family; taking a fixed number of the closest relatives behaves sensibly in both.
    related = sorted(
        ((shared_classification_nodes(config, anchor, rows), anchor) for anchor in anchors),
        key=lambda pair: (-pair[0], pair[1]),
    )
    for nodes, anchor in related[:MAX_RELATED_PIVOTS]:
        if nodes >= RELATED_PATH_NODES:
            keep(anchor, f"high-resource relative ({nodes} shared classification nodes)")

    return {
        code: {
            "reasons": why,
            "iso639_3": (rows.get(code) or {}).get("iso639_3"),
            "is_high_resource": code in anchors,
            "is_shortlist_language": code in shortlist,
        }
        for code, why in sorted(reasons.items())
    }


# Backwards-compatible alias; the structural set is what callers wanting a list should use.
pivots_for = structural_pivots


def selection(release: Path | None = None) -> dict:
    """Shortlist configs with their ISO codes and pivot sets."""
    release = release or latest_release()
    rows = load_rows(release)
    configs = shortlist_configs(rows)
    out = {}
    for config in configs:
        row = rows[config]
        out[config] = {
            "finewiki_config": config,
            "iso639_3": row["iso639_3"],
            "language_name": row["language_name"],
            "opportunity_rank": row["opportunity_rank"],
            "finewiki_articles": row["finewiki_articles"],
            "pivots": pivots_for(config, rows),
        }
    return {"release": release.name, "count": len(out), "languages": out}


def main() -> int:
    data = selection()
    print(f"release {data['release']}: {data['count']} shortlist languages")
    for config, entry in data["languages"].items():
        pivots = ", ".join(
            f"{code}{'*' if info['is_shortlist_language'] else ''}"
            for code, info in entry["pivots"].items()
        )
        print(f"  {entry['opportunity_rank']:>3} {config:<8} ({entry['iso639_3'] or '?':<4}) {pivots}")
    print("  (* = itself a shortlist language)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
