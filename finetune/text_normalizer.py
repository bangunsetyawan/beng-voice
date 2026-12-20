import difflib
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
_ID_DIGITS = ("nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan")

_UNIT_MAP: dict[str, str] = {
    "ms": "milidetik",
    "Hz": "hertz",
    "kHz": "kilohertz",
    "MHz": "megahertz",
    "GHz": "gigahertz",
    "Mbps": "megabit per detik",
    "Gbps": "gigabit per detik",
    "kbps": "kilobit per detik",
    "KB": "kilobita",
    "MB": "megabita",
    "GB": "gigabita",
    "TB": "terabita",
    "dB": "desibel",
    "dBFS": "desibel",
    "dBTP": "desibel true peak",
    "st": "semiton",
    "LUFS": "LUFS",
    "WPM": "kata per menit",
    "CCU": "CCU",
    "%": "persen",
}

_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(_UNIT_MAP.keys(), key=len, reverse=True))
_PROTECT_TAG_RE = re.compile(r"\[jeda:\s*[0-9]+(?:\.[0-9]+)?\s*\]|\[/?(?:tenang|narator|tegas|pelan)\]", flags=re.IGNORECASE)
_PLACEHOLDER_TAG_RE = re.compile(r"\[(tenang|narator|tegas|pelan)\]\s*teks\s*\[/\1\]", flags=re.IGNORECASE)
_FORBIDDEN_SYMBOLS_RE = re.compile(r"[|/@#*_=<>{}\\~^]")
_ENGLISH_HINT_RE = re.compile(r"(?:sh|th|ph|wh|ck|qu|oo|ee|ght|tion$|sion$)", flags=re.IGNORECASE)
_KNOWN_ID_EXCEPTIONS = {
    "khusus", "khawatir", "syarat", "masyarakat", "sinyal", "akhir", "akhirnya",
    "tahap", "tahu", "tahun", "lihat", "sehat", "paham", "memahami", "perlahan",
    "keahlian", "perhatian", "kehabisan", "bertahan", "berhasil", "kebutuhan",
    "bahwa", "bahan", "bahas", "bahasa", "hanya", "harus", "hampir", "hasil",
    "hemat", "hebat", "heran", "hewan", "hendak", "henti", "berhenti", "hening",
    "hijau", "hilang", "hingga", "hitung", "hitungan", "hidup", "hubung", "hukum",
    "huruf", "hutan", "pihak", "pilih", "pilihan", "pindah", "pikir", "dipikir",
    "bahkan", "ubah", "berubah", "perubahan", "mudah", "sudah", "lebih", "boleh",
    "oleh", "masih", "bersih", "kasih", "seluruh", "penuh", "butuh", "tumbuh",
    "jatuh", "jauh", "utuh", "sentuh", "taruh", "suruh", "ketahui", "diketahui",
    "terhadap", "berharap", "berhati", "hati", "sehari", "hari", "merah", "mewah",
    "daerah", "arah", "marah", "parah", "sarah", "cerah", "lelah", "salah", "kalah",
    "malah", "telah", "setelah", "belah", "sebelah", "olah", "sekolah", "masalah",
    "jumlah", "langkah", "tengah", "setengah", "cegah", "megah", "sungguh", "tangguh",
    "canggih", "tinggi", "hingga", "singgah", "unggul", "anggur", "anggaran",
    "sebuah", "buah", "bawah", "sawah", "tengah", "rumah", "ramah", "lemah",
    "terjemah", "amanah", "tanah", "panah", "pernah", "jenuh", "penuh", "luruh",
    "tujuh", "puluh", "sepuluh", "duapuluh", "tigapuluh", "empatpuluh", "limapuluh",
}


def int_to_id(n: int) -> str:
    """Convert non-negative integer (0 up to hundreds of billions) into Indonesian spoken words."""
    if n < 0:
        return f"minus {int_to_id(-n)}"
    if n == 0:
        return "nol"
    if n < 10:
        return _ID_ONES[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{_ID_ONES[n - 10]} belas"
    if n < 100:
        tens, ones = divmod(n, 10)
        return f"{_ID_ONES[tens]} puluh {_ID_ONES[ones]}".strip()
    if n < 200:
        rem = n - 100
        return "seratus" if rem == 0 else f"seratus {int_to_id(rem)}"
    if n < 1000:
        h, rem = divmod(n, 100)
        return f"{_ID_ONES[h]} ratus" if rem == 0 else f"{_ID_ONES[h]} ratus {int_to_id(rem)}"
    if n < 2000:
        rem = n - 1000
        return "seribu" if rem == 0 else f"seribu {int_to_id(rem)}"
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        return f"{int_to_id(th)} ribu" if rem == 0 else f"{int_to_id(th)} ribu {int_to_id(rem)}"
    if n < 1_000_000_000:
        mil, rem = divmod(n, 1_000_000)
        return f"{int_to_id(mil)} juta" if rem == 0 else f"{int_to_id(mil)} juta {int_to_id(rem)}"
    if n < 1_000_000_000_000:
        bil, rem = divmod(n, 1_000_000_000)
        return f"{int_to_id(bil)} miliar" if rem == 0 else f"{int_to_id(bil)} miliar {int_to_id(rem)}"
    tril, rem = divmod(n, 1_000_000_000_000)
    return f"{int_to_id(tril)} triliun" if rem == 0 else f"{int_to_id(tril)} triliun {int_to_id(rem)}"


def decimal_to_id(int_part: str, frac_part: str) -> str:
    """Convert Indonesian decimal number (e.g. '32', '5' -> 'tiga puluh dua koma lima', '0', '05' -> 'nol koma nol lima')."""
    int_clean = int_part.replace(".", "")
    left = int_to_id(int(int_clean))
    right = " ".join(_ID_DIGITS[int(ch)] for ch in frac_part if ch.isdigit())
    return f"{left} koma {right}".strip()


def _port_to_id(port_str: str) -> str:
    """Default port convention: 4-digit ports read digit-by-digit (e.g. 8090 -> delapan nol sembilan nol)."""
    if len(port_str) == 4:
        return " ".join(_ID_DIGITS[int(ch)] for ch in port_str)
    return int_to_id(int(port_str))


def _num_token_to_id(tok: str, allow_year: bool = False) -> str:
    """Convert a single numeric token (decimal comma, dotted thousands, year, or cardinal)."""
    if "," in tok:
        ip, fp = tok.split(",", 1)
        return decimal_to_id(ip, fp)
    if "." in tok and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):
        return int_to_id(int(tok.replace(".", "")))
    val = int(tok)
    if allow_year and 2000 <= val <= 2099:
        return _expand_year_id(val)
    return int_to_id(val)


def normalize_numbers_and_units(text: str) -> str:
    """Deterministic Indonesian number/IP/version/currency/range/unit normalizer with strict precedence."""
    out = text

    # 1. IPv4 + optional CIDR / Port
    def _repl_ip(m: re.Match) -> str:
        raw_octets = [m.group(i) for i in range(1, 5)]
        # Reject leading-zero groups like "000" so 1.000.000.000 is parsed as 1 billion, not IPv4
        if any(len(g) > 1 and g.startswith("0") for g in raw_octets):
            return m.group(0)
        octets = [int(g) for g in raw_octets]
        if any(o > 255 for o in octets):
            return m.group(0)
        spoken = " titik ".join(int_to_id(o) for o in octets)
        cidr = m.group(5)
        port = m.group(6)
        if cidr is not None:
            spoken += f" garis miring {int_to_id(int(cidr))}"
        elif port is not None:
            spoken += f" port {_port_to_id(port)}"
        return spoken

    out = re.sub(
        r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?:/(\d{1,2})|:(\d{1,5}))?\b",
        _repl_ip,
        out,
    )

    # 2a. 24/7 schedule
    out = re.sub(r"\b24/7\b", "dua puluh empat per tujuh", out)

    # 2b. Clock time in explicit time context (pukul/jam HH:MM or HH:MM WIB/WITA/WIT)
    def _repl_time_prefix(m: re.Match) -> str:
        prefix, hh, mm = m.group(1), int(m.group(2)), int(m.group(3))
        if hh > 23 or mm > 59:
            return m.group(0)
        if mm == 0:
            return f"{prefix} {int_to_id(hh)}"
        return f"{prefix} {int_to_id(hh)} lewat {int_to_id(mm)}"

    out = re.sub(r"\b(pukul|jam)\s+(\d{1,2})[:.](\d{2})\b", _repl_time_prefix, out, flags=re.IGNORECASE)

    def _repl_time_tz(m: re.Match) -> str:
        hh, mm, tz = int(m.group(1)), int(m.group(2)), m.group(3)
        if hh > 23 or mm > 59:
            return m.group(0)
        base = int_to_id(hh) if mm == 0 else f"{int_to_id(hh)} lewat {int_to_id(mm)}"
        return f"{base} {tz}"

    out = re.sub(r"\b(\d{1,2})[:.](\d{2})\s*(WIB|WITA|WIT)\b", _repl_time_tz, out)

    # 2c. Standalone port (:8090 or port 8090)
    out = re.sub(r"(?<!\w):(\d{2,5})\b", lambda m: f"port {_port_to_id(m.group(1))}", out)
    out = re.sub(r"\bport\s+(\d{2,5})\b", lambda m: f"port {_port_to_id(m.group(1))}", out, flags=re.IGNORECASE)

    # 2d. Small ratios (e.g. 1:2 -> satu banding dua)
    out = re.sub(r"\b(\d{1,3}):(\d{1,3})\b", lambda m: f"{int_to_id(int(m.group(1)))} banding {int_to_id(int(m.group(2)))}", out)

    # 3. Software versions (v3.1, v3.1.0, versi 2.2)
    def _repl_ver(m: re.Match) -> str:
        parts = m.group(1).split(".")
        return "versi " + " titik ".join(int_to_id(int(p)) for p in parts)

    out = re.sub(r"\bv(\d+(?:\.\d+)+)\b", _repl_ver, out, flags=re.IGNORECASE)
    out = re.sub(r"\bversi\s+(\d+(?:\.\d+)+)\b", _repl_ver, out, flags=re.IGNORECASE)

    # 4. Rupiah currency (Rp 150.000, Rp1.250.000, Rp 0)
    def _repl_rp(m: re.Match) -> str:
        whole = m.group(1)
        frac = m.group(2)
        spoken = decimal_to_id(whole, frac) if frac is not None else _num_token_to_id(whole)
        return f"{spoken} rupiah"

    out = re.sub(r"\bRp\.?\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?\b", _repl_rp, out)

    # 5. Number ranges (80–220 Hz, 2027–2030, 5-9 kHz)
    def _repl_range(m: re.Match) -> str:
        a, b, unit = m.group(1), m.group(2), m.group(3)
        is_year_pair = (
            a.isdigit() and b.isdigit() and 1900 <= int(a) <= 2099 and 1900 <= int(b) <= 2099 and not unit
        )
        sa = _num_token_to_id(a, allow_year=is_year_pair)
        sb = _num_token_to_id(b, allow_year=is_year_pair)
        if unit:
            return f"{sa} sampai {sb} {_UNIT_MAP[unit]}"
        return f"{sa} sampai {sb}"

    out = re.sub(
        rf"\b(\d+(?:,\d+)?)\s*[–—-]\s*(\d+(?:,\d+)?)(?:\s*({_UNIT_PATTERN})(?!\w))?",
        _repl_range,
        out,
    )

    # 6a. Rate per hour (0,00/hr or 0.00/hr -> nol koma nol nol per jam)
    def _repl_per_hr(m: re.Match) -> str:
        num = m.group(1).replace(".", ",")
        return f"{_num_token_to_id(num)} per jam"

    out = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*/hr\b", _repl_per_hr, out, flags=re.IGNORECASE)

    # 6b. Signed numbers (+4,1 dB, -14 LUFS, +0,15 st)
    def _repl_signed(m: re.Match) -> str:
        lead, sign, num, unit = m.group(1), m.group(2), m.group(3), m.group(4)
        word = "minus" if sign == "-" else "plus"
        spoken = _num_token_to_id(num)
        tail = f" {_UNIT_MAP[unit]}" if unit else ""
        return f"{lead}{word} {spoken}{tail}"

    out = re.sub(
        rf"(^|[\s(\[])([+-])(\d+(?:,\d+)?)(?:\s*({_UNIT_PATTERN})(?!\w))?",
        _repl_signed,
        out,
    )

    # 6c. Percentages (99,9%, 0%, 100%)
    out = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+|\d+(?:,\d+)?)\s*%",
        lambda m: f"{_num_token_to_id(m.group(1))} persen",
        out,
    )

    # 6d. Explicit numbers + units (32,5 ms, 100 Mbps, 1,66 GHz, 8 GB, 2856 KB, 128 kbps)
    out = re.sub(
        rf"\b(\d{{1,3}}(?:\.\d{{3}})+|\d+(?:,\d+)?)\s*({_UNIT_PATTERN})(?!\w)",
        lambda m: f"{_num_token_to_id(m.group(1))} {_UNIT_MAP[m.group(2)]}",
        out,
    )

    # 7. Indonesian decimal commas (32,5 -> tiga puluh dua koma lima) BEFORE clause split
    out = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+|\d+),(\d+)\b",
        lambda m: decimal_to_id(m.group(1), m.group(2)),
        out,
    )

    # 8. Indonesian dotted thousands (1.500, 100.000, 1.250.000)
    out = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+)\b",
        lambda m: int_to_id(int(m.group(1).replace(".", ""))),
        out,
    )

    # 9. Standalone 4-digit years 1900-2099
    def _repl_year(m: re.Match) -> str:
        y = int(m.group(1))
        if 2000 <= y <= 2099:
            return _expand_year_id(y)
        return int_to_id(y)

    out = re.sub(r"(?<!\w)(19\d{2}|20\d{2})(?!\w)", _repl_year, out)

    # 10. Remaining cardinal integers
    out = re.sub(r"\b(\d+)\b", lambda m: int_to_id(int(m.group(1))), out)

    return out


def detect_tables(text: str) -> list[dict[str, Any]]:
    """Detect raw Markdown pipe tables or tab-separated tables in script text."""
    lines = text.splitlines()
    tables: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        is_md = "|" in ln and len([c for c in ln.strip().strip("|").split("|") if c.strip()]) >= 2
        is_tsv = "\t" in ln and len([c for c in ln.split("\t") if c.strip()]) >= 2
        if is_md or is_tsv:
            kind = "markdown" if is_md else "tsv"
            start = i
            buf = [ln]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if kind == "markdown" and "|" in nxt and nxt.strip():
                    buf.append(nxt)
                    i += 1
                elif kind == "tsv" and "\t" in nxt and nxt.strip():
                    buf.append(nxt)
                    i += 1
                else:
                    break
            if len(buf) >= 2:
                raw_block = "\n".join(buf)
                tables.append({
                    "kind": kind,
                    "start_line": start + 1,
                    "end_line": start + len(buf),
                    "raw": raw_block,
                    "suggested_narration": convert_table_to_narration(raw_block),
                })
        else:
            i += 1
    return tables


def convert_table_to_narration(table_text: str) -> str:
    """Convert a Markdown or tab-separated table into objective per-row template sentences for user approval."""
    raw_lines = [ln.strip() for ln in table_text.splitlines() if ln.strip()]
    if not raw_lines:
        return ""
    is_md = any("|" in ln for ln in raw_lines)
    rows: list[list[str]] = []
    for ln in raw_lines:
        if is_md:
            # Skip Markdown separator lines like | :--- | ---: |
            if re.fullmatch(r"\|?[\s:|-]+\|?", ln):
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        else:
            cells = [c.strip() for c in ln.split("\t")]
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return table_text

    headers = rows[0]
    sentences: list[str] = []
    for r_idx, row in enumerate(rows[1:], 1):
        padded = row + [""] * max(0, len(headers) - len(row))
        lead = padded[0] or f"Baris {r_idx}"
        details: list[str] = []
        for h, val in zip(headers[1:], padded[1:]):
            if val:
                details.append(f"{h} {val}" if h else val)
        if details:
            sentences.append(f"{lead}: {', '.join(details)}.")
        else:
            sentences.append(f"{lead}.")
    return " ".join(sentences)


def audit_script(
    text: str,
    lexicon_path: Path | str | None = None,
    preset: dict[str, Any] | None = None,
    etaling_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run 0-CCU pre-render script audit (red blockers, yellow warnings, green ready)."""
    lex = load_lexicon(lexicon_path)
    rules = lex.get("punctuation_rules", {})
    split_max_words = int(rules.get("split_max_words", 20))
    resolved_etaling = _resolve_etaling_path(lexicon_path, etaling_path)
    etaling_data = load_etaling_lexicon(resolved_etaling)
    etaling_words = set((etaling_data.get("exact_words") or {}).keys()) | set((etaling_data.get("homographs") or {}).keys())
    known_words_lower = {k.lower() for k in (lex.get("word_replacements") or {}).keys()}
    known_phrases_lower = " ".join((lex.get("phrase_replacements") or {}).keys()).lower()

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    unknown_terms: list[str] = []
    ambiguous_found: list[dict[str, str]] = []

    if not (text or "").strip():
        blockers.append({"code": "empty_script", "message": "Naskah masih kosong."})

    # 1. Detect raw tables (must be approved/converted before render)
    tables = detect_tables(text)
    for tb in tables:
        blockers.append({
            "code": "raw_table",
            "message": f"Tabel {tb['kind']} mentah terdeteksi (baris {tb['start_line']}-{tb['end_line']}). Konversi dengan persetujuan sebelum render.",
        })

    # 2. Detect placeholder remnants like [narator]teks[/narator]
    for m in _PLACEHOLDER_TAG_RE.finditer(text):
        blockers.append({
            "code": "placeholder_tag",
            "message": f"Sisa placeholder ditemukan: {m.group(0)}",
        })

    # 3. Check unbalanced style tags or malformed [jeda:...]
    for tag in ("tenang", "narator", "tegas", "pelan"):
        opens = len(re.findall(rf"\[{tag}\]", text, flags=re.IGNORECASE))
        closes = len(re.findall(rf"\[/{tag}\]", text, flags=re.IGNORECASE))
        if opens != closes:
            blockers.append({
                "code": "unbalanced_style_tag",
                "message": f"Tag [{tag}] tidak seimbang (buka={opens}, tutup={closes}).",
            })
    for m in re.finditer(r"\[jeda:[^\]]*\]", text, flags=re.IGNORECASE):
        if not _JEDA_VAL_RE.match(m.group(0).strip()):
            blockers.append({
                "code": "malformed_jeda",
                "message": f"Format tag jeda tidak valid: {m.group(0)}",
            })

    # 4. Split & inspect normalized chunks
    chunks = split_script_chunks(text, lexicon_path, preset=preset, etaling_path=resolved_etaling) if (text or "").strip() else []
    total_words = sum(c["word_count"] for c in chunks)
    total_pause = sum(float(c.get("recommended_pause", 0.0)) for c in chunks)

    for idx, ch in enumerate(chunks, 1):
        tts = ch["tts_text"]
        if re.search(r"\d", tts):
            blockers.append({
                "code": "residual_digit",
                "chunk": idx,
                "message": f"Chunk #{idx} masih mengandung digit mentah: {tts[:80]}",
            })
        sym_m = _FORBIDDEN_SYMBOLS_RE.search(tts)
        if sym_m:
            blockers.append({
                "code": "residual_symbol",
                "chunk": idx,
                "message": f"Chunk #{idx} mengandung simbol tak terucap '{sym_m.group(0)}': {tts[:80]}",
            })
        if ch["word_count"] <= 2:
            warnings.append({
                "code": "short_chunk",
                "chunk": idx,
                "message": f"Chunk #{idx} terlalu pendek ({ch['word_count']} kata): '{tts}'",
            })
        elif ch["word_count"] > split_max_words:
            warnings.append({
                "code": "long_chunk",
                "chunk": idx,
                "message": f"Chunk #{idx} melebihi batas {split_max_words} kata ({ch['word_count']} kata).",
            })

    # 5. Detect unknown acronyms / foreign technical terms not in lexicon
    stripped_tags = _PROTECT_TAG_RE.sub(" ", text)
    known_units = set(_UNIT_MAP.keys()) | {u.lower() for u in _UNIT_MAP.keys()}
    seen_unk: set[str] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9-]*", stripped_tags):
        low = tok.lower()
        if tok in known_units or low in known_units or low in known_words_lower or low in etaling_words or low in _KNOWN_ID_EXCEPTIONS:
            continue
        if re.search(rf"\b{re.escape(low)}\b", known_phrases_lower):
            continue
        is_acronym = bool(re.fullmatch(r"[A-Z]{2,}[0-9]*", tok)) and tok not in ("WIB", "WITA", "WIT", "RP")
        is_camel = bool(re.search(r"[a-z][A-Z]", tok))
        is_foreign = bool(_ENGLISH_HINT_RE.search(tok)) and len(tok) >= 4
        if (is_acronym or is_camel or is_foreign) and low not in seen_unk:
            seen_unk.add(low)
            unknown_terms.append(tok)

    if unknown_terms:
        warnings.append({
            "code": "unknown_terms",
            "message": f"{len(unknown_terms)} istilah/singkatan belum tercatat di kamus: {', '.join(unknown_terms[:10])}",
        })

    # 6. Informational ambiguous conventions & unmatched homographs (yellow warning in pre-audit)
    for conv in (lex.get("ambiguous_conventions") or []):
        pat = conv.get("pattern")
        if pat and re.search(pat, stripped_tags):
            ambiguous_found.append({
                "id": conv.get("id", ""),
                "label": conv.get("label", ""),
                "default_behavior": conv.get("default_behavior", ""),
                "alternative": conv.get("alternative", ""),
            })

    unmatched_homographs = find_unmatched_homographs(stripped_tags, resolved_etaling)
    if unmatched_homographs:
        for h in unmatched_homographs:
            ambiguous_found.append(h)
        h_words = [h["id"].replace("homograph_", "") for h in unmatched_homographs]
        warnings.append({
            "code": "ambiguous_homograph",
            "message": f"{len(unmatched_homographs)} homograf tanpa konteks tetangga ±2 (pakai default): {', '.join(h_words[:10])}",
        })

    speed = float((preset or {}).get("speed", 0.98))
    est_wpm = 99.0 * speed
    est_dur_sec = round((total_words / est_wpm) * 60.0, 1) if est_wpm > 0 else 0.0
    # T4 rate ~1.2 CCU/hr; render time ~2.5x audio duration + ~4.5 min startup overhead
    est_render_min = (est_dur_sec * 2.5) / 60.0
    est_ccu_render = round((est_render_min / 60.0) * 1.2, 3)
    est_ccu_with_startup = round(((est_render_min + 4.5) / 60.0) * 1.2, 3)

    status = "red" if blockers else ("yellow" if warnings else "green")
    return {
        "status": status,
        "blockers": blockers,
        "warnings": warnings,
        "unknown_terms": unknown_terms,
        "table_detected": len(tables) > 0,
        "table_suggestions": tables,
        "ambiguous_conventions": ambiguous_found,
        "total_chunks": len(chunks),
        "total_words": total_words,
        "total_pause_sec": round(total_pause, 2),
        "estimated_duration_sec": est_dur_sec,
        "estimated_ccu_render": est_ccu_render,
        "estimated_ccu_with_startup": est_ccu_with_startup,
    }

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


def _resolve_etaling_path(lexicon_path: Path | str | None = None, etaling_path: Path | str | None = None) -> Path:
    if etaling_path is not None:
        return Path(etaling_path)
    if lexicon_path is not None:
        cand = Path(lexicon_path).parent / "etaling_lexicon.json"
        if cand.exists():
            return cand
    return DEFAULT_ETALING


def _force_binary_etaling(text: str) -> str:
    """Ensure TTS output uses only binary e (pepet) / é (taling) and never emits è or ê."""
    return text.replace("è", "é").replace("È", "É").replace("ê", "e").replace("Ê", "E")


def _is_protected_phonetic_phrase(src: str, dst: str) -> bool:
    """Protect foreign phonetic phrase respellings (e.g. open-source -> open sors), not Indonesian reduplications."""
    src_low = src.strip().lower()
    dst_low = dst.strip().lower()
    if src_low.replace("-", " ") == dst_low:
        return False
    if "enggak" in src_low or "nggak" in src_low:
        return False
    return True


def _is_protected_phonetic_word(src: str) -> bool:
    """Protect foreign/acronym phonetic word respellings (e.g. router -> ruter, charger -> carjer)."""
    low = src.strip().lower()
    if low in _NON_ALIAS_SHORT_ID:
        return False
    if low.isdigit():
        return False
    return True


def load_etaling_lexicon(etaling_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(etaling_path) if etaling_path else DEFAULT_ETALING
    key = str(path.resolve()) if path.exists() else str(path)
    if key not in _ETALING_CACHE:
        if not path.exists():
            _ETALING_CACHE[key] = {"exact_words": {}, "homographs": {}, "possessive_suffixes": ["nya", "ku", "mu", "lah", "kah"]}
        else:
            _ETALING_CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
    return _ETALING_CACHE[key]


def _match_case_exact(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


_TOKEN_SCAN_RE = re.compile(r"__BV(?:TAG|LEX)\d+__|[A-Za-zÀ-ÿ]+")
_LEX_PLACEHOLDER_RE = re.compile(r"^__BVLEX(\d+)__$")
_TAG_PLACEHOLDER_RE = re.compile(r"^__BVTAG(\d+)__$")


def _expand_context_words(tok: str, protected_lex: list[str] | None) -> list[str]:
    if _TAG_PLACEHOLDER_RE.match(tok):
        return []
    m_lex = _LEX_PLACEHOLDER_RE.match(tok)
    if m_lex and protected_lex is not None:
        idx = int(m_lex.group(1))
        if 0 <= idx < len(protected_lex):
            return [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", protected_lex[idx])]
        return []
    return [tok.lower()]


def _neighbor_window_words(
    tokens: list[str],
    pos: int,
    window: int = 2,
    protected_lex: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Collect up to `window` context words immediately to the left and right of token `pos`."""
    prev_words: list[str] = []
    i = pos - 1
    while i >= 0 and len(prev_words) < window:
        exp = _expand_context_words(tokens[i], protected_lex)
        for w in reversed(exp):
            prev_words.append(w)
            if len(prev_words) >= window:
                break
        i -= 1

    next_words: list[str] = []
    j = pos + 1
    while j < len(tokens) and len(next_words) < window:
        exp = _expand_context_words(tokens[j], protected_lex)
        for w in exp:
            next_words.append(w)
            if len(next_words) >= window:
                break
        j += 1
    return prev_words, next_words


def resolve_homograph_token(
    word: str,
    prev_words: list[str],
    next_words: list[str],
    entry: dict[str, Any],
) -> tuple[str, bool]:
    """Resolve an Indonesian e-homograph using ±2 neighbor words (layer 2) with domain default fallback (layer 1)."""
    default_form = _force_binary_etaling(str(entry.get("default", word.lower())))
    variants: dict[str, list[str]] = entry.get("variants") or {}

    # Distance-weighted neighbor list: (distance, normalized_word)
    neighbors: list[tuple[int, str]] = []
    for dist, w in enumerate(prev_words, 1):
        neighbors.append((dist, w.replace("é", "e").replace("è", "e").replace("ê", "e")))
    for dist, w in enumerate(next_words, 1):
        neighbors.append((dist, w.replace("é", "e").replace("è", "e").replace("ê", "e")))

    # Optional capital cue (e.g. 'Serang' capitalized near Banten/kota/di/ke)
    cap_cue = entry.get("capital_cue")
    cap_cues_words = {c.lower() for c in (entry.get("capital_cue_neighbors") or [])}
    if cap_cue and word and word[0].isupper() and any(nw in cap_cues_words for _, nw in neighbors):
        return _force_binary_etaling(str(cap_cue)), True

    best_form: str | None = None
    best_score = (-1, -99)  # (match_count, -min_distance)
    for form, cues in variants.items():
        cue_set = {c.lower() for c in cues}
        matched_dists = [dist for dist, nw in neighbors if nw in cue_set]
        if matched_dists:
            score = (len(matched_dists), -min(matched_dists))
            if score > best_score:
                best_score = score
                best_form = _force_binary_etaling(form)

    if best_form is not None:
        return best_form, True
    return default_form, False


def find_unmatched_homographs(
    text: str,
    etaling_path: Path | str | None = None,
    protected_lex: list[str] | None = None,
) -> list[dict[str, str]]:
    """Return ambiguous_conventions entries for homographs in text that did not match ±2 neighbor rules."""
    data = load_etaling_lexicon(etaling_path)
    homographs: dict[str, dict[str, Any]] = data.get("homographs") or {}
    exact: dict[str, str] = data.get("exact_words") or {}
    suffixes: list[str] = data.get("possessive_suffixes", ["nya", "ku", "mu", "lah", "kah"])
    if not homographs:
        return []

    matches = list(_TOKEN_SCAN_RE.finditer(text))
    tokens = [m.group(0) for m in matches]
    seen: set[str] = set()
    unmatched: list[dict[str, str]] = []

    for idx, tok in enumerate(tokens):
        if _TAG_PLACEHOLDER_RE.match(tok) or _LEX_PLACEHOLDER_RE.match(tok):
            continue
        if any(ch in tok for ch in ("é", "É", "è", "È")):
            continue
        low = tok.lower()
        if "e" not in low:
            continue
        hom_key: str | None = None
        if low in homographs:
            hom_key = low
        elif low not in exact:
            for suf in suffixes:
                if low.endswith(suf) and len(low) > len(suf) + 1:
                    stem = low[: -len(suf)]
                    if stem in homographs:
                        hom_key = stem
                        break
        if hom_key is None or hom_key in seen:
            continue
        prev_w, next_w = _neighbor_window_words(tokens, idx, window=2, protected_lex=protected_lex)
        _, matched = resolve_homograph_token(tok, prev_w, next_w, homographs[hom_key])
        if not matched:
            seen.add(hom_key)
            meta = homographs[hom_key]
            unmatched.append({
                "id": f"homograph_{hom_key}",
                "label": f"Homograf '{hom_key}': {meta.get('label', meta.get('default', hom_key))}",
                "default_behavior": str(meta.get("default", hom_key)),
                "alternative": str(meta.get("alternative", "")),
            })
    return unmatched


def apply_etaling_marks(
    text: str,
    etaling_path: Path | str | None = None,
    protected_lex: list[str] | None = None,
) -> str:
    """Annotate confirmed Indonesian e-taling words with binary 'é'/'É' tokens for Chatterbox.

    Precedence: protected placeholders (untouched) > homographs (layer 2 ±2 window, layer 1 default)
    > explicit exact_words root entries > possessive clitics (nya/ku/mu/lah/kah).
    """
    data = load_etaling_lexicon(etaling_path)
    exact: dict[str, str] = data.get("exact_words", {})
    homographs: dict[str, dict[str, Any]] = data.get("homographs", {})
    suffixes: list[str] = data.get("possessive_suffixes", ["nya", "ku", "mu", "lah", "kah"])
    if not exact and not homographs:
        return _force_binary_etaling(text)

    matches = list(_TOKEN_SCAN_RE.finditer(text))
    if not matches:
        return _force_binary_etaling(text)
    tokens = [m.group(0) for m in matches]

    out_parts: list[str] = []
    cursor = 0
    for idx, m in enumerate(matches):
        out_parts.append(text[cursor : m.start()])
        cursor = m.end()
        word = m.group(0)

        if _TAG_PLACEHOLDER_RE.match(word) or _LEX_PLACEHOLDER_RE.match(word):
            out_parts.append(word)
            continue
        if any(ch in word for ch in ("é", "É", "è", "È", "ê", "Ê")):
            out_parts.append(_force_binary_etaling(word))
            continue
        low = word.lower()
        if "e" not in low:
            out_parts.append(word)
            continue

        # 1. Contextual homograph resolver (layer 2 ±2 window -> layer 1 domain default)
        if low in homographs:
            prev_w, next_w = _neighbor_window_words(tokens, idx, window=2, protected_lex=protected_lex)
            resolved, _ = resolve_homograph_token(word, prev_w, next_w, homographs[low])
            out_parts.append(_match_case_exact(word, resolved))
            continue

        # 2. Explicit root/exact entry ALWAYS beats derived/clitic decomposition
        if low in exact:
            out_parts.append(_match_case_exact(word, _force_binary_etaling(exact[low])))
            continue

        # 3. Existing possessive clitics (nya/ku/mu/lah/kah)
        replaced: str | None = None
        for suf in suffixes:
            if low.endswith(suf) and len(low) > len(suf) + 1:
                stem = low[: -len(suf)]
                if stem in homographs:
                    prev_w, next_w = _neighbor_window_words(tokens, idx, window=2, protected_lex=protected_lex)
                    resolved, _ = resolve_homograph_token(word[: -len(suf)], prev_w, next_w, homographs[stem])
                    replaced = _match_case_exact(word, resolved + suf)
                    break
                if stem in exact:
                    replaced = _match_case_exact(word, _force_binary_etaling(exact[stem]) + suf)
                    break
        out_parts.append(replaced if replaced is not None else word)

    out_parts.append(text[cursor:])
    return _force_binary_etaling("".join(out_parts))


def normalize_for_tts(
    text: str,
    lexicon_path: Path | str | None = None,
    for_training: bool = False,
    override_word_map: dict[str, str] | None = None,
    apply_etaling: bool = True,
    etaling_path: Path | str | None = None,
) -> str:
    """Normalize Indonesian numbers, units, abbreviations, loanwords, reduplications, and phrasing for Chatterbox T3.

    When `for_training=True`, avoids injecting artificial commas from inference phrase rules and
    skips capitalized English acronym phonetic respellings so transcript timing matches audio.
    """
    lex = load_lexicon(lexicon_path)
    out = re.sub(r"\s+", " ", text).strip()

    # Protect [jeda:X] and style tags from number/punctuation rewriting
    protected_tags: list[str] = []
    protected_lex: list[str] = []

    def _stash_tag(m: re.Match) -> str:
        idx = len(protected_tags)
        protected_tags.append(m.group(0))
        return f" __BVTAG{idx}__ "

    def _stash_lex(val: str) -> str:
        idx = len(protected_lex)
        protected_lex.append(_force_binary_etaling(val))
        return f"__BVLEX{idx}__"

    out = _PROTECT_TAG_RE.sub(_stash_tag, out)

    if not for_training:
        # 1. Multi-word phrase replacements FIRST (preserves hyphenated English phrases like round-trip time)
        phrases = lex.get("phrase_replacements", {})
        for src in sorted(phrases.keys(), key=len, reverse=True):
            dst = phrases[src]
            protect = _is_protected_phonetic_phrase(src, dst)
            pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)
            if protect:
                out = pattern.sub(lambda m, r=dst: _stash_lex(_match_case(m.group(0), r)), out)
            else:
                out = pattern.sub(lambda m, r=dst: _match_case(m.group(0), r), out)

        # 2. Deterministic number, IP, version, currency, range, decimal & unit normalization
        out = normalize_numbers_and_units(out)
    else:
        # Training mode: only expand simple percent signs
        out = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 persen", out)

    # 3. Single-word replacements (lexicon + optional runtime overrides)
    words = dict(lex.get("word_replacements", {}))
    if override_word_map:
        words.update(override_word_map)
    for src in sorted(words.keys(), key=len, reverse=True):
        has_upper = any(c.isupper() for c in src)
        if for_training and has_upper:
            continue
        dst = words[src]
        protect = _is_protected_phonetic_word(src)
        flags = 0 if has_upper else re.IGNORECASE
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=flags)
        if flags == 0:
            if protect:
                out = pattern.sub(lambda _m, r=dst: _stash_lex(r), out)
            else:
                out = pattern.sub(dst, out)
        else:
            if protect:
                out = pattern.sub(lambda m, r=dst: _stash_lex(_match_case(m.group(0), r)), out)
            else:
                out = pattern.sub(lambda m, r=dst: _match_case(m.group(0), r), out)

    # 4. Expand hyphenated Indonesian reduplications repeatedly (e.g. berbelit-belit -> berbelit belit)
    prev = None
    while prev != out:
        prev = out
        out = re.sub(r"\b([A-Za-zÀ-ÿ]{2,})-([A-Za-zÀ-ÿ]{2,})\b", r"\1 \2", out)

    # 5. Em-dash / en-dash to comma pause
    out = re.sub(r"\s*[—–]\s*", ", ", out)

    # Restore protected tags
    for idx, tag_txt in enumerate(protected_tags):
        out = out.replace(f"__BVTAG{idx}__", tag_txt)

    out = re.sub(r"\s+", " ", out).strip()
    if apply_etaling:
        resolved_etaling = _resolve_etaling_path(lexicon_path, etaling_path)
        out = apply_etaling_marks(out, resolved_etaling, protected_lex=protected_lex)

    # Restore protected phonetic loanword outputs AFTER apply_etaling_marks so they are never overwritten
    for idx, lex_txt in enumerate(protected_lex):
        out = out.replace(f"__BVLEX{idx}__", lex_txt)

    return _force_binary_etaling(re.sub(r"\s+", " ", out).strip())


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


def diff_normalized_words(orig_text: str, norm_text: str) -> dict[str, Any]:
    """Compare raw text vs normalized TTS text at token level so the UI can highlight machine edits."""
    orig_clean = _PROTECT_TAG_RE.sub(" ", orig_text or "")
    orig_words = orig_clean.split()
    norm_words = (norm_text or "").split()

    def _cmp_key(tok: str) -> str:
        return tok.lower()

    sm = difflib.SequenceMatcher(
        None,
        [_cmp_key(w) for w in orig_words],
        [_cmp_key(w) for w in norm_words],
    )
    tokens: list[dict[str, Any]] = []
    changes: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for idx in range(j1, j2):
                w = norm_words[idx]
                tokens.append({
                    "text": w,
                    "changed": False,
                    "orig": None,
                    "has_etaling": ("é" in w or "É" in w),
                })
        elif tag in ("replace", "insert"):
            orig_span = " ".join(orig_words[i1:i2]).strip()
            norm_span = " ".join(norm_words[j1:j2]).strip()
            if norm_span:
                changes.append({"orig": orig_span, "norm": norm_span})
            for idx in range(j1, j2):
                w = norm_words[idx]
                tokens.append({
                    "text": w,
                    "changed": True,
                    "orig": orig_span or None,
                    "has_etaling": ("é" in w or "É" in w),
                })
        elif tag == "delete":
            orig_span = " ".join(orig_words[i1:i2]).strip()
            if orig_span:
                changes.append({"orig": orig_span, "norm": ""})
    return {"changes": changes, "tokens": tokens}


def split_script_chunks(
    text: str,
    lexicon_path: Path | str | None = None,
    override_word_map: dict[str, str] | None = None,
    preset: dict[str, Any] | None = None,
    etaling_path: Path | str | None = None,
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
        norm_sent = normalize_for_tts(
            orig_sent,
            lexicon_path,
            for_training=False,
            override_word_map=override_word_map,
            etaling_path=etaling_path,
        )
        sent_diff = diff_normalized_words(orig_sent, norm_sent)
        sent_tokens = sent_diff["tokens"]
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

        tok_cursor = 0
        for p_idx, part in enumerate(sub_parts):
            is_last_part = p_idx == len(sub_parts) - 1
            part_words = part.split()
            part_tokens = sent_tokens[tok_cursor : tok_cursor + len(part_words)]
            tok_cursor += len(part_words)
            part_changes: list[dict[str, str]] = []
            seen_change_orig: set[tuple[str, str]] = set()
            for tk in part_tokens:
                if tk["changed"]:
                    pair = (tk["orig"] or "", tk["text"])
                    if pair not in seen_change_orig:
                        seen_change_orig.add(pair)
                        part_changes.append({"orig": tk["orig"] or "", "norm": tk["text"]})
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
                "orig_text": orig_sent if len(sub_parts) == 1 else " ".join(
                    (tk["orig"] if tk["changed"] and tk["orig"] else tk["text"]) for tk in part_tokens
                ),
                "tts_text": part,
                "norm_tokens": part_tokens,
                "norm_changes": part_changes,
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
