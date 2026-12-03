#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""presence-blind 泄漏检查：字符 n-gram 重叠。

公开工具。本文件不含任何题目文本，也不写死任何本机路径，所有输入都从命令行给出。
会引用密封题目片段的详细结果只写入 --report 指定的文件，该文件必须放在密封目录内。
标准输出只打印汇总数字和不透明的题目编号，可以抄进公开文档。

检查三件事：
1. 密封题目两两之间（跨题、跨类、跨表）共享的字符 n-gram；
2. 每道密封题与开发方现有合成集共享的 n-gram；
3. 公开文件里是否出现密封题目的 n-gram（交付前的反向扫描）。

两种取法同时计算并分别报告：
- runs：只在连续的汉字/假名段内取，标点、空格、拉丁字母和〈…〉/〔…〕标注都会切断字符段；
- bridged：先删去标注和一切非汉字/假名字符再取，跨标点接续。密封题按每个字符串
  （一个话轮、一段 script、一条 her_line 或一条叠放）接续；参照语料和公开文件按行接续。
  bridged 的 n-gram 集包含 runs 的，所以它的结果是约束性的。

只用标准库。运行：python -I leak_check.py --help
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

CJK_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]+")
KANA = re.compile(r"[぀-ヿ]")
MARKUP = re.compile(r"〈[^〉]*〉|〔[^〕]*〕")
U_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
MODES = ("runs", "bridged")

TEXT_EXT = {
    ".py", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".json", ".jsonl", ".ndjson",
    ".md", ".txt", ".csv", ".tsv", ".yaml", ".yml", ".toml", ".html", ".htm",
    ".log", ".sqlite", ".db", ".xml", ".ini", ".cfg",
}
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "site-packages",
    ".mypy_cache", ".pytest_cache",
}
DEFAULT_TEXT_KEYS = "u,script,text,elicit,her_line,her_prev"
DEFAULT_MENTION = r"(?i)episode|cue|recall|claim"


def seqs_of(text: str, mode: str) -> list[str]:
    text = MARKUP.sub("", text) if mode == "bridged" else MARKUP.sub(" ", text)
    runs = CJK_RUN.findall(text)
    if mode == "runs":
        return runs
    joined = "".join(runs)
    return [joined] if joined else []


def grams(seqs: list[str], n: int) -> set[str]:
    out: set[str] = set()
    for r in seqs:
        for i in range(len(r) - n + 1):
            out.add(r[i:i + n])
    return out


def collect(obj, keys: set[str], acc: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys and isinstance(v, str):
                acc.append(v)
            elif isinstance(v, (dict, list)):
                collect(v, keys, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, keys, acc)


def load_units(paths: list[str], keys: set[str]) -> list[dict]:
    units = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        items = data["items"] if isinstance(data, dict) else data
        label = os.path.basename(p)
        for it in items:
            acc: list[str] = []
            collect(it, keys, acc)
            unit = {"file": label, "id": str(it.get("id"))}
            for mode in MODES:
                seqs: list[str] = []
                for s in acc:
                    seqs.extend(seqs_of(s, mode))
                unit[mode] = seqs
            units.append(unit)
    return units


def unit_name(u: dict) -> str:
    return f"{u['file']}:{u['id']}"


def pairwise(units: list[dict], mode: str, n: int, top: int):
    sets = [grams(u[mode], n) for u in units]
    inv: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        for g in s:
            inv[g].append(i)
    shared: dict[tuple[int, int], list[str]] = defaultdict(list)
    for g, idx in inv.items():
        if len(idx) > 1:
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    shared[(idx[a], idx[b])].append(g)
    rows = []
    for (a, b), gs in shared.items():
        denom = max(1, min(len(sets[a]), len(sets[b])))
        rows.append({
            "a": unit_name(units[a]), "b": unit_name(units[b]),
            "shared": len(gs), "ratio": round(len(gs) / denom, 4),
            "ngrams": sorted(gs),
        })
    rows.sort(key=lambda r: (-r["shared"], -r["ratio"], r["a"], r["b"]))
    summary = {
        "mode": mode, "n": n,
        "units": len(units),
        "pairs_total": len(units) * (len(units) - 1) // 2,
        "pairs_with_overlap": len(rows),
        "max_shared": rows[0]["shared"] if rows else 0,
        "max_ratio": max((r["ratio"] for r in rows), default=0.0),
    }
    return summary, rows[:top], sets


def iter_files(path: str):
    if os.path.isfile(path):
        yield path
        return
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for f in sorted(files):
            yield os.path.join(root, f)


def ref_file_list(args, mention: re.Pattern) -> list[tuple[str, bool]]:
    """Return (path, needs_content_mention_check)."""
    out: list[tuple[str, bool]] = []
    for p in args.ref or []:
        out.extend((f, False) for f in iter_files(p))
    for p in args.ref_mention or []:
        for f in iter_files(p):
            rel = os.path.relpath(f, p)
            out.append((f, not mention.search(rel)))
    for root, prefixes in args.ref_prefixed or []:
        pxs = [x for x in prefixes.split(",") if x]
        for d in sorted(os.listdir(root)):
            full = os.path.join(root, d)
            if os.path.isdir(full) and any(d.startswith(px) for px in pxs):
                out.extend((f, False) for f in iter_files(full))
    return out


def _check_seq(seq, sealed_mode, ns, first_file, hits, path):
    nmin = ns[0]
    base = sealed_mode[nmin]
    length = len(seq)
    for i in range(length - nmin + 1):
        g = seq[i:i + nmin]
        if g in base:
            hits[nmin][g] += 1
            first_file[nmin].setdefault(g, path)
            for n in ns[1:]:
                if i + n <= length:
                    gn = seq[i:i + n]
                    if gn in sealed_mode[n]:
                        hits[n][gn] += 1
                        first_file[n].setdefault(gn, path)


def scan_refs(files, sealed: dict, mention: re.Pattern, max_bytes: int, progress: bool):
    """sealed[mode][n] -> set of sealed n-grams."""
    ns = sorted(sealed["runs"])
    nmin = ns[0]
    stats = Counter()
    seen_files: set[bytes] = set()
    seen = {mode: set() for mode in MODES}
    first_file = {mode: {n: {} for n in ns} for mode in MODES}
    hits = {mode: {n: Counter() for n in ns} for mode in MODES}
    for k, (path, need_mention) in enumerate(files):
        if progress and k % 2000 == 0:
            print(f"  ... {k}/{len(files)} files", file=sys.stderr, flush=True)
        ext = os.path.splitext(path)[1].lower()
        if ext and ext not in TEXT_EXT:
            stats["skipped_ext"] += 1
            continue
        try:
            size = os.path.getsize(path)
        except OSError:
            stats["unreadable"] += 1
            continue
        if size > max_bytes:
            stats["skipped_big"] += 1
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            stats["unreadable"] += 1
            continue
        if not ext and b"\x00" in data[:4096]:
            stats["skipped_binary"] += 1
            continue
        digest = hashlib.sha1(data).digest()
        if digest in seen_files:
            stats["duplicate_files"] += 1
            continue
        seen_files.add(digest)
        text = data.decode("utf-8", "ignore")
        if "\\u" in text:
            text = U_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
        if need_mention and not mention.search(text):
            stats["excluded_no_mention"] += 1
            continue
        stats["files_scanned"] += 1
        stats["bytes_scanned"] += size
        for line in text.splitlines():
            runs = CJK_RUN.findall(line)
            if not runs:
                continue
            for run in runs:
                stats["cjk_chars"] += len(run)
                if len(run) < nmin:
                    continue
                hr = hash(run)
                if hr in seen["runs"]:
                    continue
                seen["runs"].add(hr)
                _check_seq(run, sealed["runs"], ns, first_file["runs"], hits["runs"], path)
            joined = "".join(runs) if len(runs) > 1 else runs[0]
            if len(joined) < nmin:
                continue
            hj = hash(joined)
            if hj in seen["bridged"]:
                continue
            seen["bridged"].add(hj)
            _check_seq(joined, sealed["bridged"], ns, first_file["bridged"], hits["bridged"], path)
    return stats, first_file, hits


def scan_public(paths: list[str], sealed: dict):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as fh:
            lines = fh.read().splitlines()
        for lineno, line in enumerate(lines, 1):
            for mode in MODES:
                seqs = seqs_of(line, mode)
                for n, sset in sealed[mode].items():
                    hit = sorted(grams(seqs, n) & sset)
                    if hit:
                        rows.append({"file": p, "line": lineno, "mode": mode, "n": n,
                                     "count": len(hit), "ngrams": hit})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True, help="密封题目 JSON 文件（顶层 items 数组）")
    ap.add_argument("--text-keys", default=DEFAULT_TEXT_KEYS, help="计入刺激文本的字段名，逗号分隔")
    ap.add_argument("--n", default="5,6", help="n 值，逗号分隔；最小的 n 用作预筛")
    ap.add_argument("--ref", action="append", help="参照语料：文件或目录（递归，全部计入）")
    ap.add_argument("--ref-mention", action="append",
                    help="参照语料目录：仅计入路径或内容提到 --mention 正则的文件")
    ap.add_argument("--ref-prefixed", nargs=2, action="append", metavar=("ROOT", "PREFIXES"),
                    help="ROOT 下名字以任一前缀（逗号分隔）开头的子目录，全部计入")
    ap.add_argument("--mention", default=DEFAULT_MENTION, help="--ref-mention 用的正则")
    ap.add_argument("--max-mb", type=float, default=256.0, help="单个参照文件大小上限（MB）")
    ap.add_argument("--public", nargs="*", default=[], help="要反向扫描的公开文件")
    ap.add_argument("--report", help="详细报告 JSON（含片段，必须放在密封目录内）")
    ap.add_argument("--top", type=int, default=200, help="报告里保留的最高重叠条目数")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)

    ns = sorted({int(x) for x in args.n.split(",") if x.strip()})
    keys = {k.strip() for k in args.text_keys.split(",") if k.strip()}
    mention = re.compile(args.mention)

    units = load_units(args.items, keys)
    kana_chars = sum(len(KANA.findall("".join(u["runs"]))) for u in units)
    report: dict = {
        "tool": "leak_check.py",
        "params": {"n": ns, "modes": list(MODES), "text_keys": sorted(keys), "mention": args.mention,
                   "items": [os.path.basename(p) for p in args.items]},
        "units": len(units),
        "unit_cjk_chars": sum(len("".join(u["runs"])) for u in units),
        "unit_kana_chars": kana_chars,
        "pairwise": {}, "refs": {}, "public": {},
    }
    print(f"units: {len(units)}; CJK chars in units: {report['unit_cjk_chars']}; kana chars: {kana_chars}")

    sealed_sets: dict = {mode: {} for mode in MODES}
    per_unit_sets: dict = {mode: {} for mode in MODES}
    for mode in MODES:
        for n in ns:
            summary, top_rows, sets = pairwise(units, mode, n, args.top)
            per_unit_sets[mode][n] = sets
            sealed_sets[mode][n] = set().union(*sets) if sets else set()
            report["pairwise"][f"{mode}:{n}"] = {"summary": summary, "top_pairs": top_rows}
            print(f"[pairwise {mode} n={n}] pairs with any shared n-gram: {summary['pairs_with_overlap']}/"
                  f"{summary['pairs_total']}; max shared: {summary['max_shared']}; "
                  f"max ratio: {summary['max_ratio']}")
            if top_rows:
                ids = ", ".join(f"{r['a']}~{r['b']}({r['shared']})" for r in top_rows[:8])
                print(f"    top pairs: {ids}")

    files = ref_file_list(args, mention)
    if files:
        stats, first_file, hits = scan_refs(files, sealed_sets, mention,
                                            int(args.max_mb * 1024 * 1024), args.progress)
        report["refs"]["stats"] = dict(stats)
        report["refs"]["file_candidates"] = len(files)
        print(f"[refs] candidates: {len(files)}; scanned: {stats['files_scanned']}; "
              f"duplicates: {stats['duplicate_files']}; skipped ext/big/binary: "
              f"{stats['skipped_ext']}/{stats['skipped_big']}/{stats['skipped_binary']}; "
              f"no-mention excluded: {stats['excluded_no_mention']}; "
              f"bytes: {stats['bytes_scanned']}; CJK chars: {stats['cjk_chars']}")
        for mode in MODES:
            for n in ns:
                hit_keys = set(first_file[mode][n])
                rows = []
                for u, s in zip(units, per_unit_sets[mode][n]):
                    sh = sorted(s & hit_keys)
                    if sh:
                        rows.append({"unit": unit_name(u), "shared": len(sh),
                                     "ratio": round(len(sh) / max(1, len(s)), 4),
                                     "ngrams": [{"g": g, "first_ref": first_file[mode][n][g],
                                                 "ref_seqs": hits[mode][n][g]} for g in sh]})
                rows.sort(key=lambda r: (-r["shared"], -r["ratio"], r["unit"]))
                summ = {"mode": mode, "n": n, "sealed_ngrams": len(sealed_sets[mode][n]),
                        "hit_ngrams": len(hit_keys), "units_with_hits": len(rows),
                        "max_unit_shared": rows[0]["shared"] if rows else 0,
                        "max_unit_ratio": max((r["ratio"] for r in rows), default=0.0)}
                report["refs"][f"{mode}:{n}"] = {"summary": summ, "top_units": rows[:args.top]}
                print(f"[refs {mode} n={n}] sealed n-grams found in refs: {summ['hit_ngrams']}/"
                      f"{summ['sealed_ngrams']}; units with hits: {summ['units_with_hits']}/{len(units)}; "
                      f"max per unit: {summ['max_unit_shared']} (ratio {summ['max_unit_ratio']})")
                if rows:
                    print("    top units: " + ", ".join(f"{r['unit']}({r['shared']})" for r in rows[:8]))

    if args.public:
        rows = scan_public(args.public, sealed_sets)
        report["public"] = {"files": [os.path.basename(p) for p in args.public], "hits": rows}
        for mode in MODES:
            for n in ns:
                nrows = [r for r in rows if r["n"] == n and r["mode"] == mode]
                print(f"[public {mode} n={n}] files: {len(args.public)}; lines with hits: {len(nrows)}; "
                      f"hit n-grams: {sum(r['count'] for r in nrows)}")
                for r in nrows[:20]:
                    print(f"    {os.path.basename(r['file'])}:{r['line']} ({r['count']})")

    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print(f"report written: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
