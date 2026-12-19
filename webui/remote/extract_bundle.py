import zipfile
from pathlib import Path

bundle = Path("/content/bv_bundle.zip")
with zipfile.ZipFile(bundle) as zf:
    names = zf.namelist()
    zf.extractall("/content")
required = [
    "infer_v2.py", "infer_pipeline_v2.py", "text_normalizer.py", "infer_job.json",
    "voice_presets_v2.json", "pronunciation_lexicon.json", "etaling_lexicon.json",
]
missing = [n for n in required if not (Path("/content") / n).exists()]
refs = sorted(p.name for p in Path("/content/refs").glob("*.wav"))
# bersihkan sisa render lama di VM yang sama (bila ada)
for old in (Path("/content/infer_pipeline_v2.log"), Path("/content/infer_pipeline_v2.pid")):
    if old.exists():
        old.unlink()
print(f"files={len(names)} refs={refs} missing={missing}")
print("BUNDLE_OK" if not missing and refs else "BUNDLE_FAIL")
