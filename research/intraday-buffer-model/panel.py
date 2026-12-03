"""Deterministic panels and prompt contract for the intraday CPU model study."""
from hashlib import sha256

ARMS = ("recent", "lexical", "buffer", "full")
LETTERS = "ABCD"
PLAIN_LIMIT = 300
PHYSICAL_WIDTH = 336


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def render(query, options, context):
    if len(options) != 4 or len(set(options)) != 4:
        raise ValueError("four distinct options are required")
    choices = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, options))
    return f"Use only the evidence. Choose A, B, C or D.\nQuestion: {query}\n{choices}\nEvidence:\n{context}\nAnswer:"


def select(rows):
    held = [r for r in rows if r["split"] == "holdout"]
    if len({r["case_id"] for r in held}) != len(held):
        raise ValueError("duplicate held-out case_id")
    families = sorted({r["family"] for r in held})
    if len(families) != 6:
        raise ValueError("expected six held-out families")
    by_id, groups, missing = {}, [], []
    for family in families:
        for answerable in (True, False):
            best = {}
            for r in held:
                if type(r["answerable"]) is not bool or type(r["gold_index"]) is not int or not 0 <= r["gold_index"] < 4:
                    raise ValueError("malformed selection metadata")
                if (r["family"], r["answerable"]) != (family, answerable):
                    continue
                key = (digest("intraday-small-v1|" + r["case_id"]), r["case_id"])
                pos = r["gold_index"]
                best[pos] = min(key, best.get(pos, key))
                by_id[r["case_id"]] = r
            if best:
                groups.append(best)
            else:
                missing.append([family, answerable])
    paths = {(0, 0, 0, 0): ()}
    for group in groups:
        next_paths = {}
        for counts, path in paths.items():
            for pos, key in group.items():
                counts2 = list(counts)
                counts2[pos] += 1
                counts2 = tuple(counts2)
                path2 = path + (key,)
                if counts2 not in next_paths or path2 < next_paths[counts2]:
                    next_paths[counts2] = path2
        paths = next_paths
    counts, choice = min(paths.items(), key=lambda x: (sum(v*v for v in x[0]), x[1]))
    return [by_id[cid] for _, cid in choice], {"families": families, "missing_strata": missing, "positions": counts}


def case_row(key, arm, query, options, context, gold, family, answerable):
    return dict(case_id=key, arm=arm, prompt=render(query, options, context), gold_index=gold,
                family=family, answerable=answerable)


def rows_for_cases(selected):
    panel = []
    for i, r in enumerate(selected):
        if set(r["arms"]) != set(ARMS):
            raise ValueError("source arm set differs")
        for arm in ARMS[i%4:] + ARMS[:i%4]:
            payload = r["arms"][arm]
            row = case_row(r["case_id"], arm, r["query"], r["options"], payload["context"],
                           r["gold_index"], r["family"], r["answerable"])
            if row["prompt"] != payload["prompt"]:
                raise ValueError(f"prompt reconstruction differs for {r['case_id']}/{arm}")
            panel.append(row)
    return panel


def study_panel(rows):
    selected, selection = select(rows)
    panel = rows_for_cases(selected)
    repeat = next(r for r in panel if r["arm"] == "buffer")
    return panel + [dict(repeat, repeat_of=[repeat["case_id"], repeat["arm"]])], selection


def census_panel(rows):
    primary, _ = select(rows)
    seen = {r["case_id"] for r in primary}
    held = [r for r in rows if r["split"] == "holdout"]
    if len(held) != 228:
        raise ValueError("census requires all 228 held-out cases")
    extra = sorted((r for r in held if r["case_id"] not in seen),
                   key=lambda r: (digest("intraday-census-v1|" + r["case_id"]), r["case_id"]))
    return rows_for_cases(extra), {"holdout_count": len(held), "primary_cases": sorted(seen),
                                  "additional_cases": [r["case_id"] for r in extra]}


def controls():
    base = ["Red tray", "Blue tray", "Green tray", "Unknown from the evidence"]
    question = "Which tray holds the brass key?"
    contexts = ["An observer put the brass key in the red tray.",
                "An observer put the brass key in the blue tray.",
                "An observer polished the brass key in the lobby."]
    panel = []
    for rotation in range(4):
        options = base[rotation:] + base[:rotation]
        for arm, context, original in zip(("red", "blue", "unobserved"), contexts, (0, 1, 3)):
            panel.append(case_row(f"tray-{rotation}", arm, question, options, context,
                                  options.index(base[original]), "controlled-tray", original != 3))
    return panel + [dict(panel[0], repeat_of=["tray-0", "red"])], {}
