import json
import re
from pathlib import Path
from typing import Any

DEFAULT_LEXICON = Path(__file__).resolve().parent / "pronunciation_lexicon.json"
DEFAULT_ETALING = Path(__file__).resolve().parent / "etaling_lexicon.json"
_ETALING_CACHE: dict[str, dict[str, Any]] = {}

_STYLE_BLOCK_RE = re.compile(r"\[(tenang|narator|tegas|pelan)\](.*?)\[/\1\]", flags=re.IGNORECASE | re.DOTALL)
_JEDA_SPLIT_RE = re.compile(r"(\[jeda:\s*[0-9]+(?:\.[0-9]+)?\s*\])", flags=re.IGNORECASE)
_JEDA_VAL_RE = re.compile(r"^\[jeda:\s*([0-9]+(?:\.[0-9]+)?)\s*\]$", flags=re.IGNORECASE)
_ID_ONES = ("", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan")

STYLE_DELTAS: dict[str, dict[str, float]] = {
    "narator": {},
    "tenang": {"exaggeration_delta": -0.14, "speed_delta": -0.04, "pitch_semitone_delta": -0.25, "pause_mult": 1.15},
    "pelan": {"exaggeration_delta": -0.14, "speed_delta": -0.04, "pitch_semitone_delta": -0.25, "pause_mult": 1.15},
    "tegas": {"exaggeration_delta": 0.10, "speed_delta": 0.02, "pitch_semitone_delta": 0.15, "pause_mult": 0.92},
}

_PAUSE_KEY_BY_PUNCT: dict[str, tuple[str, float]] = {
    "question": ("pause_question_sec", 0.68),
    "exclamation": ("pause_exclamation_sec", 0.56),
    "colon": ("pause_colon_sec", 0.42),
    "paragraph": ("pause_paragraph_sec", 0.88),
    "clause": ("pause_clause_sec", 0.22),
    "period": ("pause_sentence_sec", 0.46),
}

_NATURAL_BREAK_WORDS = {
    "dan", "atau", "tapi", "tetapi", "namun", "sedangkan", "sementara",
    "karena", "sebab", "sehingga", "agar", "supaya", "kalau", "jika",
    "ketika", "saat", "lalu", "kemudian", "yang", "untuk", "dengan",
    "tanpa", "sebelum", "sesudah", "setelah", "hingga", "sampai",
}

_NON_ALIAS_SHORT_ID = {
    "yg", "dgn", "utk", "dlm", "tsb", "dsb", "dll", "dkk",
    "enggak", "nggak", "gak", "ngga", "gimana", "sebetulnya", "kayak", "banget", "rp",
}


def resolve_style_preset(base_preset: dict[str, Any], style_override: str | None) -> dict[str, Any]:
    """Apply style tag ([tenang]/[narator]/[tegas]/[pelan]) as a delta while preserving base ref."""
    eff = dict(base_preset)
    if not style_override:
        return eff
    delta = STYLE_DELTAS.get(style_override.strip().lower())
    if not delta:
        return eff
    if "exaggeration_delta" in delta:
        eff["exaggeration"] = round(max(0.20, min(0.95, float(eff.get("exaggeration", 0.60)) + delta["exaggeration_delta"])), 3)
    if "speed_delta" in delta:
        eff["speed"] = round(max(0.80, min(1.20, float(eff.get("speed", 1.00)) + delta["speed_delta"])), 3)
    if "pitch_semitone_delta" in delta:
        eff["pitch_semitone"] = round(max(-3.0, min(3.0, float(eff.get("pitch_semitone", 0.0)) + delta["pitch_semitone_delta"])), 3)
    pause_mult = delta.get("pause_mult")
    if pause_mult is not None:
        for pk, (_, default_v) in _PAUSE_KEY_BY_PUNCT.items():
            key_name = _PAUSE_KEY_BY_PUNCT[pk][0]
            eff[key_name] = round(max(0.0, min(4.0, float(eff.get(key_name, default_v)) * pause_mult)), 3)
    return eff


def resolve_chunk_pause(
    chunk: dict[str, Any],
    active_preset: dict[str, Any],
    is_last_chunk_of_sec: bool,
    is_final_global_chunk: bool,
) -> float:
    """Single source of truth for pause duration after a chunk across normalizer, infer_v2, and Web UI."""
    if is_final_global_chunk:
        return 0.0
    explicit_pause = chunk.get("explicit_pause_sec")
    if explicit_pause is not None:
        return round(max(0.0, float(explicit_pause)), 3)
    if is_last_chunk_of_sec:
        return round(float(active_preset.get("pause_paragraph_sec", 0.88)), 3)
    punct_type = str(chunk.get("punct_type", "period"))
    key_name, fallback = _PAUSE_KEY_BY_PUNCT.get(punct_type, ("pause_sentence_sec", 0.46))
    return round(float(active_preset.get(key_name, fallback)), 3)


def _norm_alias_key(text: str) -> str:
    t = text.lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    t = t.replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def build_eval_alias_map(lexicon_path: Path | str | None = None) -> dict[str, str]:
    """Build canonical ASR alias map so phonetic lexicon respellings match Whisper transcriptions."""
    lex = load_lexicon(lexicon_path)
    aliases: dict[str, str] = {
        "ey ai": "ai",
        "ei ai": "ai",
        "e i": "ai",
        "e ai": "ai",
    }
    for section_key in ("word_replacements", "phrase_replacements"):
        for src, dst in (lex.get(section_key) or {}).items():
            src_n = _norm_alias_key(src)
            dst_n = _norm_alias_key(dst)
            if not src_n or not dst_n or src_n == dst_n:
                continue
            if src_n in _NON_ALIAS_SHORT_ID:
                continue
            if src_n.isdigit():
                continue
            if any(c.isupper() for c in src) or len(dst_n.split()) > len(src_n.split()) or src_n != dst_n:
                # Skip Indonesian reduplications (src "terus-menerus" == dst "terus menerus" already filtered above)
                aliases[dst_n] = src_n
    for k, v in (lex.get("asr_aliases") or {}).items():
        kn, vn = _norm_alias_key(k), _norm_alias_key(v)
        if kn and vn and kn != vn:
            aliases[kn] = vn
    return aliases


def _split_long_clause(clause: str, max_words: int, min_clause_words: int = 4) -> list[str]:
    """Recursively split any clause longer than max_words at natural Indonesian conjunctions."""
    words = clause.split()
    if max_words <= 0 or len(words) <= max_words:
        return [clause]

    target = len(words) // 2
    lo = max(min_clause_words, len(words) - max_words)
    hi = min(max_words, len(words) - min_clause_words)
    if lo > hi:
        lo = min(max_words, max(1, min_clause_words))
        hi = min(max_words, len(words) - 1)

    best_idx: int | None = None
    best_dist = 10**9
    for idx in range(lo, hi + 1):
        w_clean = re.sub(r"[^a-zA-ZÀ-ÿ]", "", words[idx]).lower()
        if w_clean in _NATURAL_BREAK_WORDS:
            dist = abs(idx - target)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

    if best_idx is None:
        best_idx = min(max_words, max(lo, target))

    left = " ".join(words[:best_idx]).strip()
    right = " ".join(words[best_idx:]).strip()
    if not left or not right:
        return [clause]
    return _split_long_clause(left, max_words, min_clause_words) + _split_long_clause(right, max_words, min_clause_words)


def _expand_year_id(year: int) -> str:
    """Expand 4-digit years 2000-2099 into joined Indonesian spoken format."""
    if year == 2000:
        return "duaribu"
    rem = year - 2000
    if 1 <= rem <= 9:
        return f"duaribu {_ID_ONES[rem]}"
    if rem == 10:
        return "duaribu sepuluh"
    if rem == 11:
        return "duaribu sebelas"
    if 12 <= rem <= 19:
        return f"duaribu {_ID_ONES[rem - 10]}belas"
    tens, ones = divmod(rem, 10)
    tens_word = f"{_ID_ONES[tens]}puluh"
    return f"duaribu {tens_word} {_ID_ONES[ones]}" if ones else f"duaribu {tens_word}"


def load_lexicon(lexicon_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(lexicon_path) if lexicon_path else DEFAULT_LEXICON
    if not path.exists():
        return {"word_replacements": {}, "phrase_replacements": {}, "punctuation_rules": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _match_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl
    if orig and orig[0].isupper() and repl and repl[0].islower():
        return repl[0].upper() + repl[1:]
    return repl


def load_etaling_lexicon(etaling_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(etaling_path) if etaling_path else DEFAULT_ETALING
    key = str(path.resolve()) if path.exists() else str(path)
    if key not in _ETALING_CACHE:
        if not path.exists():
            _ETALING_CACHE[key] = {"exact_words": {}, "possessive_suffixes": ["nya", "ku", "mu", "lah", "kah"]}
        else:
            _ETALING_CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
    return _ETALING_CACHE[key]


def _match_case_exact(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def apply_etaling_marks(text: str, etaling_path: Path | str | None = None) -> str:
    """Annotate confirmed Indonesian e-taling words with explicit 'é'/'É' tokens for Chatterbox."""
    data = load_etaling_lexicon(etaling_path)
    exact: dict[str, str] = data.get("exact_words", {})
    suffixes: list[str] = data.get("possessive_suffixes", ["nya", "ku", "mu", "lah", "kah"])
    if not exact:
        return text

    def _repl(m: re.Match) -> str:
        word = m.group(0)
        if any(ch in word for ch in ("é", "É", "è", "È")):
            return word
        low = word.lower()
        if "e" not in low:
            return word
        if low in exact:
            return _match_case_exact(word, exact[low])
        for suf in suffixes:
            if low.endswith(suf) and len(low) > len(suf) + 1:
                stem = low[: -len(suf)]
                if stem in exact:
                    return _match_case_exact(word, exact[stem] + suf)
        return word

    return re.sub(r"[A-Za-zÀ-ÿ]+", _repl, text)


def normalize_for_tts(
    text: str,
    lexicon_path: Path | str | None = None,
    for_training: bool = False,
    override_word_map: dict[str, str] | None = None,
    apply_etaling: bool = True,
) -> str:
    """Normalize Indonesian abbreviations, loanwords, reduplications, and phrasing for Chatterbox T3.

    When `for_training=True`, avoids injecting artificial commas from inference phrase rules and
    skips capitalized English acronym phonetic respellings so transcript timing matches audio.
    """
    lex = load_lexicon(lexicon_path)
    out = re.sub(r"\s+", " ", text).strip()

    # Percent signs: 100% -> 100 persen
    out = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 persen", out)

    if not for_training:
        # Apply multi-word phrase replacements (longest first, case-insensitive)
        phrases = lex.get("phrase_replacements", {})
        for src in sorted(phrases.keys(), key=len, reverse=True):
            dst = phrases[src]
            pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)
            out = pattern.sub(lambda m, r=dst: _match_case(m.group(0), r), out)

    # Apply single-word replacements (lexicon + optional runtime overrides)
    words = dict(lex.get("word_replacements", {}))
    if override_word_map:
        words.update(override_word_map)
    for src in sorted(words.keys(), key=len, reverse=True):
        has_upper = any(c.isupper() for c in src)
        if for_training and has_upper:
            continue
        dst = words[src]
        flags = 0 if has_upper else re.IGNORECASE
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=flags)
        if flags == 0:
            out = pattern.sub(dst, out)
        else:
            out = pattern.sub(lambda m, r=dst: _match_case(m.group(0), r), out)

    # Generic fallback for 4-digit years 2000-2099 (after explicit lexicon/override map)
    if not for_training:
        out = re.sub(r"(?<!\w)(20\d{2})(?!\w)", lambda m: _expand_year_id(int(m.group(1))), out)

    # Expand hyphenated Indonesian reduplications repeatedly (e.g. berbelit-belit -> berbelit belit)
    prev = None
    while prev != out:
        prev = out
        out = re.sub(r"\b([A-Za-z]{2,})-([A-Za-z]{2,})\b", r"\1 \2", out)

    # Em-dash / en-dash to comma pause
    out = re.sub(r"\s*[—–]\s*", ", ", out)
    out = re.sub(r"\s+", " ", out).strip()
    if apply_etaling:
        etaling_cand = Path(lexicon_path).parent / "etaling_lexicon.json" if lexicon_path else DEFAULT_ETALING
        out = apply_etaling_marks(out, etaling_cand if etaling_cand.exists() else DEFAULT_ETALING)
    return out


def _extract_style_spans(paragraph: str) -> list[tuple[str | None, str]]:
    spans: list[tuple[str | None, str]] = []
    pos = 0
    for m in _STYLE_BLOCK_RE.finditer(paragraph):
        if m.start() > pos:
            pre = paragraph[pos : m.start()].strip()
            if pre:
                spans.append((None, pre))
        inner = m.group(2).strip()
        if inner:
            spans.append((m.group(1).lower(), inner))
        pos = m.end()
    if pos < len(paragraph):
        tail = paragraph[pos:].strip()
        if tail:
            spans.append((None, tail))
    return spans or [(None, paragraph.strip())]


def _extract_jeda_segments(span_text: str) -> list[tuple[str, float | None]]:
    """Split a style span at [jeda:X] markers, attaching explicit_pause_sec to the preceding text."""
    tokens = _JEDA_SPLIT_RE.split(span_text)
    segments: list[tuple[str, float | None]] = []
    buf = ""
    for tok in tokens:
        if not tok:
            continue
        m = _JEDA_VAL_RE.match(tok.strip())
        if m:
            if buf.strip():
                segments.append((buf.strip(), float(m.group(1))))
                buf = ""
            elif segments:
                prev_txt, prev_pause = segments[-1]
                segments[-1] = (prev_txt, float(m.group(1)) if prev_pause is None else max(prev_pause, float(m.group(1))))
        else:
            buf = f"{buf} {tok}".strip() if buf else tok.strip()
    if buf.strip():
        segments.append((buf.strip(), None))
    return segments


def split_script_chunks(
    text: str,
    lexicon_path: Path | str | None = None,
    override_word_map: dict[str, str] | None = None,
    preset: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split a script into expressive, punctuation-, max-word-, and [jeda:X]-aware chunks ready for T3 synthesis."""
    lex = load_lexicon(lexicon_path)
    rules = lex.get("punctuation_rules", {})
    split_max_words = int(rules.get("split_max_words", 20))
    clause_min_sent_words = int(rules.get("split_clause_min_words", 11))
    min_clause_words = int(rules.get("min_clause_words", 4))
    merge_clause_max_words = int(rules.get("merge_clause_max_words", 10))
    q_boost = float(rules.get("exaggeration_boost_question", 0.14))
    e_boost = float(rules.get("exaggeration_boost_exclamation", 0.16))
    close_speed = float(rules.get("closing_sentence_speed_mult", 0.95))

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    raw_segments: list[tuple[str, bool, float | None, str | None]] = []

    for p in paragraphs:
        spans = _extract_style_spans(p)
        para_pieces: list[tuple[str, float | None, str | None]] = []
        for style_ovr, span_txt in spans:
            for seg_txt, explicit_pause in _extract_jeda_segments(span_txt):
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", seg_txt) if s.strip()]
                for s_idx, s in enumerate(sents):
                    ep = explicit_pause if (s_idx == len(sents) - 1) else None
                    para_pieces.append((s, ep, style_ovr))
        for idx, (s, ep, style_ovr) in enumerate(para_pieces):
            raw_segments.append((s, idx == len(para_pieces) - 1, ep, style_ovr))

    chunks: list[dict[str, Any]] = []
    total_segs = len(raw_segments)
    for seg_idx, (orig_sent, is_para_end, explicit_pause_sec, style_override) in enumerate(raw_segments):
        norm_sent = normalize_for_tts(orig_sent, lexicon_path, for_training=False, override_word_map=override_word_map)
        raw_words = orig_sent.split()
        words = norm_sent.split()
        is_closing = seg_idx == total_segs - 1

        # Balanced clause splitting for natural breathing on sentences with commas/semicolons/colons
        sub_parts: list[str] = []
        if len(words) >= clause_min_sent_words and any(p in norm_sent for p in (",", ";", ":")):
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", norm_sent) if c.strip()]
            if len(clauses) > 1:
                buf = ""
                for cl in clauses:
                    if not buf:
                        buf = cl
                    elif len(buf.split()) < min_clause_words:
                        buf = f"{buf} {cl}"
                    elif len(buf.split()) + len(cl.split()) <= merge_clause_max_words:
                        buf = f"{buf} {cl}"
                    else:
                        sub_parts.append(buf)
                        buf = cl
                if buf:
                    if sub_parts and len(buf.split()) < min_clause_words:
                        sub_parts[-1] = f"{sub_parts[-1]} {buf}"
                    else:
                        sub_parts.append(buf)
            else:
                sub_parts = [norm_sent]
        else:
            sub_parts = [norm_sent]

        # Enforce split_max_words on every sub-part (even without punctuation)
        bounded_parts: list[str] = []
        for sp in sub_parts:
            bounded_parts.extend(_split_long_clause(sp, split_max_words, min_clause_words))
        sub_parts = bounded_parts

        for p_idx, part in enumerate(sub_parts):
            is_last_part = p_idx == len(sub_parts) - 1
            stripped = part.rstrip()
            is_q = stripped.endswith("?")
            is_e = stripped.endswith("!")
            is_colon = stripped.endswith((":", "..."))

            exag_delta = 0.0
            if is_q:
                exag_delta = q_boost
            elif is_e:
                exag_delta = e_boost

            chunk_explicit_pause = explicit_pause_sec if is_last_part else None

            if not is_last_part:
                punct_type = "clause"
            elif chunk_explicit_pause is not None:
                punct_type = "explicit_tag"
            elif is_para_end and len(paragraphs) > 1:
                punct_type = "paragraph"
            elif is_q:
                punct_type = "question"
            elif is_e:
                punct_type = "exclamation"
            elif is_colon:
                punct_type = "colon"
            else:
                punct_type = "period"

            is_closing_chunk = is_closing and is_last_part
            chunk_obj: dict[str, Any] = {
                "index": len(chunks) + 1,
                "raw_text": orig_sent if is_last_part else part,
                "tts_text": part,
                "word_count": len(part.split()),
                "punct_type": punct_type,
                "explicit_pause_sec": chunk_explicit_pause,
                "style_override": style_override,
                "is_question": is_q,
                "is_exclamation": is_e,
                "is_closing": is_closing_chunk,
                "exag_delta": round(exag_delta, 3),
                "speed_mult": close_speed if is_closing_chunk else 1.0,
            }
            if preset is not None:
                active_p = resolve_style_preset(preset, style_override)
                pause = resolve_chunk_pause(
                    chunk_obj,
                    active_p,
                    is_last_chunk_of_sec=(is_para_end and is_last_part),
                    is_final_global_chunk=is_closing_chunk,
                )
            else:
                fallback_preset = {
                    "pause_clause_sec": float(rules.get("pause_after_clause_sec", 0.22)),
                    "pause_colon_sec": float(rules.get("pause_after_colon_sec", 0.42)),
                    "pause_sentence_sec": float(rules.get("pause_after_period_sec", 0.46)),
                    "pause_exclamation_sec": float(rules.get("pause_after_exclamation_sec", 0.56)),
                    "pause_question_sec": float(rules.get("pause_after_question_sec", 0.68)),
                    "pause_paragraph_sec": float(rules.get("pause_after_paragraph_sec", 0.88)),
                }
                pause = resolve_chunk_pause(
                    chunk_obj,
                    fallback_preset,
                    is_last_chunk_of_sec=(is_para_end and is_last_part and len(paragraphs) > 1),
                    is_final_global_chunk=is_closing_chunk,
                )
            chunk_obj["recommended_pause"] = pause
            chunks.append(chunk_obj)
    return chunks


if __name__ == "__main__":
    sample = (
        "Memasuki tahun 2027 hingga 2030, aturan main hidup kita sedang berubah cepat. "
        "Jadi, pertanyaannya sederhana: [jeda:0.35] apakah ijazah lama masih cukup? [jeda:0.65] "
        "Jawabannya jelas, [jeda:0.25] tidak lagi!"
    )
    print("=== NORMALIZED (INFERENCE) ===")
    print(normalize_for_tts(sample, for_training=False))
    print("\n=== CHUNKS ===")
    for c in split_script_chunks(sample):
        print(c)
