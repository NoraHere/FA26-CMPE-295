"""Equation finder for written math solutions (standard library only).

find_equations(text) -> (equations, skipped)

An equation is a chain  expr = expr [= expr ...]  where every expr uses only numbers
(digits, optional decimals), + - * / and parentheses.  Values are exact Fractions.

What is deliberately NOT counted as an equation (it goes to `skipped`, so a human can see it):
  * anything with a letter-variable next to it:  "x = 5", "3x = 6", "x + 3 = 5", "x2 = 6"
  * a number glued to ':' or '#' or a letter on its left ("3:30 = ...", "Q2 = ...")
  * a right side that continues with a dangling operator ("= 5 + x")
Things that ARE counted but flagged: '$' next to a number and '%' inside an equation.

Verdicts: "true" (exact), "true_rounded" (right side is a literal with >= ROUND_MIN_DECIMALS
decimals and the left value rounds half-up to it), "false", "undefined" (division by zero).
Rounding is only applied when the right side SHOWS decimals; "7 / 2 = 4" stays false.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

ROUND_MIN_DECIMALS = 1

_RUN = re.compile(r"[0-9.+\-*/()=$% \t]+")
_TOK = re.compile(r"\d+(?:\.\d+)?|\.\d+|[+\-*/()$%]|\.|=")

# A word directly before a left side (or after a right side) that means the numbers are part of a
# bigger prose calculation ("$10 x 1.2 = $12", "3/5 of 15 = 9", "5 plus 3 = 8"): not counted.
OPERATOR_WORDS = {"x", "times", "plus", "minus", "divided", "multiplied", "over"}


class _Tok:
    __slots__ = ("kind", "text", "start", "end")

    def __init__(self, kind, text, start, end):
        self.kind, self.text, self.start, self.end = kind, text, start, end


def _tokens(text: str, a: int, b: int) -> list[_Tok]:
    out = []
    for m in _TOK.finditer(text, a, b):
        t = m.group()
        kind = "num" if (t[0].isdigit() or (t[0] == "." and len(t) > 1)) else ("junk" if t == "." else
                                             "eq" if t == "=" else t)
        out.append(_Tok(kind, t, m.start(), m.end()))
    return out


class _Undef(Exception):
    pass


def _parse_expr(toks: list[_Tok], i: int, flags: set, allow_neg: bool):
    """Longest valid expression starting at toks[i]: returns (value|None, end_index) or None.
    value None means 'undefined' (division by zero)."""
    neg = False
    if allow_neg and i < len(toks) and toks[i].kind == "-":
        neg, i = True, i + 1
    r = _parse_sum(toks, i, flags)
    if r is None:
        return None
    v, j = r
    return (None if v is None else (-v if neg else v)), j


def _parse_sum(toks, i, flags):
    r = _parse_prod(toks, i, flags)
    if r is None:
        return None
    v, i = r
    while i < len(toks) and toks[i].kind in "+-":
        nxt = _parse_prod(toks, i + 1, flags)
        if nxt is None:
            break
        w, j = nxt
        v = None if v is None or w is None else (v + w if toks[i].kind == "+" else v - w)
        i = j
    return v, i


def _parse_prod(toks, i, flags):
    r = _parse_atom(toks, i, flags)
    if r is None:
        return None
    v, i = r
    while i < len(toks) and toks[i].kind in "*/":
        nxt = _parse_atom(toks, i + 1, flags)
        if nxt is None:
            break
        w, j = nxt
        if v is None or w is None:
            v = None
        elif toks[i].kind == "*":
            v = v * w
        else:
            v = None if w == 0 else v / w
        i = j
    return v, i


def _parse_atom(toks, i, flags):
    if i >= len(toks):
        return None
    k = toks[i].kind
    if k == "$":
        flags.add("currency")
        return _parse_atom(toks, i + 1, flags)
    if k == "num":
        v = Fraction(toks[i].text)
        i += 1
        if i < len(toks) and toks[i].kind == "%":
            flags.add("percent")
            i += 1
        return v, i
    if k == "(":
        r = _parse_sum(toks, i + 1, flags)
        if r is not None and r[1] < len(toks) and toks[r[1]].kind == ")":
            return r[0], r[1] + 1
    return None


def round_half_up(x: Fraction, d: int) -> Fraction:
    s = 10 ** d
    y = abs(x) * s
    n = (y + Fraction(1, 2)).__floor__()
    return Fraction(n if x >= 0 else -n, s)


def decimals_shown(literal: str) -> int:
    return len(literal.split(".")[1]) if "." in literal else 0


def _verdict(vals: list, part_texts: list[str]) -> str:
    verdict = "true"
    for k in range(len(vals) - 1):
        a, b = vals[k], vals[k + 1]
        if a is None or b is None:
            return "undefined"
        if a == b:
            continue
        lit = part_texts[k + 1].strip().lstrip("-")
        if re.fullmatch(r"\d+\.\d+", lit) and decimals_shown(lit) >= ROUND_MIN_DECIMALS \
                and round_half_up(a, decimals_shown(lit)) == b:
            verdict = "true_rounded"
            continue
        return "false"
    return verdict


def find_equations(text: str) -> tuple[list[dict], list[dict]]:
    eqs: list[dict] = []
    skipped: list[dict] = []
    for run in _RUN.finditer(text):
        if "=" not in run.group():
            continue
        toks = _tokens(text, run.start(), run.end())
        # split the token stream on '='
        parts: list[list[_Tok]] = [[]]
        for t in toks:
            if t.kind == "eq":
                parts.append([])
            else:
                parts[-1].append(t)
        chain: Optional[dict] = None     # {"parts": [(toks, value)], "ambiguous": str|None}

        def close(chain, last_end_tok):
            if chain is None or len(chain["parts"]) < 2:
                return
            first, last = chain["parts"][0][0][0], chain["parts"][-1][0][-1]
            raw = text[first.start:last.end]
            vals = [v for _, v in chain["parts"]]
            texts = [text[p[0].start:p[-1].end] for p, _ in chain["parts"]]
            rec = {"text": raw, "start": first.start, "end": last.end,
                   "parts": texts, "values": [None if v is None else str(v) for v in vals],
                   "flags": sorted(chain["flags"])}
            if chain["ambiguous"]:
                rec["reason"] = chain["ambiguous"]
                skipped.append(rec)
            else:
                rec["verdict"] = _verdict(vals, texts)
                rec["result"] = None if vals[-1] is None else str(vals[-1])
                eqs.append(rec)

        for pi, ptoks in enumerate(parts):
            flags: set = set()
            if pi == 0:
                # longest valid suffix of the left part
                found = None
                for s in range(len(ptoks)):
                    r = _parse_expr(ptoks, s, flags, False)
                    if r is not None and r[1] == len(ptoks):
                        found = (s, r[0])
                        break
                    flags.clear()
                if found is None:
                    chain = None
                    if "=" in run.group():
                        skipped.append({"text": text[run.start():run.end()].strip(), "reason": "no_left_expression",
                                        "start": run.start(), "end": run.end()})
                    continue
                s, v = found
                amb = None
                if s > 0 and (ptoks[s - 1].kind in "+-*/($%" or
                              (ptoks[s - 1].kind == "junk" and ptoks[s - 1].end == ptoks[s].start)):
                    amb = "operator_or_fragment_before"       # "x + 3 = 5", ".5 = ..."
                else:
                    pre = text[ptoks[s].start - 1] if ptoks[s].start > 0 else " "
                    if pre.isalpha() or pre in ":#_^'\u2019,":
                        amb = "glued_to_left_symbol"          # "3:30 = ...", "x2 = 6"
                    else:
                        w = re.search(r"([A-Za-z]+)\s*$", text[:ptoks[s].start])
                        if (w and w.group(1).lower() in OPERATOR_WORDS) or \
                                re.search(r"[\d)]\s+of\s+$", text[:ptoks[s].start]):     # "3/5 of 15 = 9"
                            amb = "operator_word_before"      # "$10 x 1.2 = $12", "3/5 of 15 = 9"
                chain = {"parts": [(ptoks[s:], v)], "ambiguous": amb, "flags": set(flags)}
                continue
            # parts after '='
            if not ptoks:
                close(chain, None)
                chain = None
                continue
            flags = set()
            r = _parse_expr(ptoks, 0, flags, True)
            if r is None:
                close(chain, None)
                chain = None
                continue
            v, j = r
            used, rest = ptoks[:j], ptoks[j:]
            if chain is None:
                continue
            chain["parts"].append((used, v))
            chain["flags"] |= flags
            if rest and rest[0].kind in "+-*/(" and rest[0].kind != "":
                chain["ambiguous"] = chain["ambiguous"] or "dangling_operator_after"
            last_part = pi == len(parts) - 1
            if last_part:
                nxt = text[used[-1].end] if used[-1].end < len(text) else " "
                if nxt == ":" and not chain["ambiguous"]:
                    chain["ambiguous"] = "glued_to_right_symbol"
                w = re.match(r"\s*([A-Za-z]+)", text[used[-1].end:])
                if w and w.group(1).lower() in OPERATOR_WORDS and not chain["ambiguous"]:
                    chain["ambiguous"] = "operator_word_after"    # "= 5 times ..."
                close(chain, used[-1])
                chain = None
            elif rest:
                # a new chain starts in the remainder (adjacent equations in one run)
                close(chain, used[-1])
                chain = None
                found = None
                fl: set = set()
                for s in range(len(rest)):
                    rr = _parse_expr(rest, s, fl, False)
                    if rr is not None and rr[1] == len(rest):
                        found = (s, rr[0])
                        break
                    fl.clear()
                if found:
                    s, vv = found
                    chain = {"parts": [(rest[s:], vv)], "flags": set(fl),
                             "ambiguous": "operator_or_fragment_before"
                    if s > 0 and rest[s - 1].kind in "+-*/($%" else None}
        # unreachable tail: a chain still open at the end only has one part
    eqs.sort(key=lambda e: e["start"])
    return eqs, skipped
