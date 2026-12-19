import datetime
import json
import math
import random
import shutil
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

META_PATH = Path("/content/dataset_v4/metadata.jsonl")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
OUT_DIR = Path("/content/out_ft_v4")
CKPT_DIR = Path("/content/ckpt_v4")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_V31_CKPT = DRIVE_MODELS_DIR / "beng_t3_v3_1.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_TEXT_LEN = 256
MAX_SPEECH_LEN = 800
MAX_EPOCHS = 6
PATIENCE_HALF_EPOCHS = 4
BASE_LR = 1.5e-4
MIN_LR = 1.5e-5
LORA_R = 24
LORA_ALPHA = 48.0
LORA_DROPOUT = 0.05
LOSS_TEXT_WEIGHT = 0.15
CFG_DROP_PROB = 0.10

HELD_OUT_FULL_SOURCES = {"bagian4.flac", "suarabeng-bonus.flac"}
TARGET_LEAF_NAMES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "speech_head"}
EXCLUDED_SUBSTRINGS = ("text_emb", "text_head", "cond_enc", "emotion_adv_fc", "spkr")


class LoRALinear(nn.Module):
    """Dependency-free LoRA wrapper over nn.Linear with exact zero-init B and clean merge."""

    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.r = r
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_d = self.drop(x).to(dtype=self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scale
        return out + lora_out.to(dtype=out.dtype)

    def merged_weight_fp16_cpu(self) -> torch.Tensor:
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        w = self.base.weight.detach().float() + delta
        return w.to("cpu", dtype=torch.float16).contiguous()


def inject_lora(t3: nn.Module) -> list[str]:
    for p in t3.parameters():
        p.requires_grad = False

    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    all_linear_names = []
    for full_name, mod in t3.named_modules():
        if isinstance(mod, nn.Linear):
            all_linear_names.append(full_name)
            if any(ex in full_name for ex in EXCLUDED_SUBSTRINGS):
                continue
            leaf = full_name.split(".")[-1]
            if leaf in TARGET_LEAF_NAMES:
                parts = full_name.split(".")
                parent = t3
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                targets.append((parent, parts[-1], full_name, mod))

    wrapped = []
    for parent, attr, full_name, lin in targets:
        setattr(parent, attr, LoRALinear(lin, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT))
        wrapped.append(full_name)

    if len(wrapped) < 100:
        print(f"GAGAL_REPLAN: Only wrapped {len(wrapped)} LoRA layers! Linear sample: {all_linear_names[:25]}", flush=True)
        raise RuntimeError(f"LORA_WRAP_TOO_FEW:{len(wrapped)}")
    return wrapped


def export_merged_t3_state_dict(
    t3: nn.Module,
    orig_v31_keys: set[str],
    orig_text_emb: torch.Tensor,
    orig_text_head_w: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    lora_prefixes: set[str] = set()
    for name, mod in t3.named_modules():
        if isinstance(mod, LoRALinear):
            lora_prefixes.add(name)
            merged[f"{name}.weight"] = mod.merged_weight_fp16_cpu()
            if mod.base.bias is not None:
                merged[f"{name}.bias"] = mod.base.bias.detach().to("cpu", dtype=torch.float16).contiguous()

    for k, v in t3.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k:
            continue
        if any(k.startswith(p + ".base.") for p in lora_prefixes):
            continue
        if k not in merged:
            merged[k] = v.detach().to("cpu", dtype=torch.float16 if v.is_floating_point() else v.dtype).contiguous()

    if set(merged.keys()) != orig_v31_keys:
        missing = sorted(orig_v31_keys - set(merged.keys()))[:10]
        extra = sorted(set(merged.keys()) - orig_v31_keys)[:10]
        print(f"GAGAL_REPLAN: Merged key mismatch! missing={missing} extra={extra}", flush=True)
        raise RuntimeError("MERGED_KEY_MISMATCH")

    emb_diff = float((merged["text_emb.weight"].float() - orig_text_emb).abs().max().item())
    if emb_diff > 1e-4:
        print(f"GAGAL_REPLAN: text_emb changed during LoRA! max_abs_diff={emb_diff}", flush=True)
        raise RuntimeError(f"TEXT_EMB_DRIFT:{emb_diff}")

    if orig_text_head_w is not None and "text_head.weight" in merged:
        hd_diff = float((merged["text_head.weight"].float() - orig_text_head_w).abs().max().item())
        if hd_diff > 1e-4:
            print(f"GAGAL_REPLAN: text_head changed during LoRA! max_abs_diff={hd_diff}", flush=True)
            raise RuntimeError(f"TEXT_HEAD_DRIFT:{hd_diff}")

    return merged


def vec_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(float(torch.norm(a.float() - b.float(), p=2).item()), 6)


def pad_or_trim_cond(tokens: torch.Tensor, target_len: int) -> torch.Tensor:
    cur = tokens.size(0)
    if cur == target_len:
        return tokens
    if cur > target_len:
        return tokens[:target_len]
    return F.pad(tokens, (0, target_len - cur), value=0)


def collate_cross_utterance(
    indices: list[int],
    items: list[dict],
    pool_indices: list[int],
    by_style: dict[str, list[int]],
    t3_hp,
    rng: random.Random,
    deterministic_pairs: dict[int, int] | None = None,
    cfg_drop_prob: float = 0.0,
) -> dict:
    text_list, sp_list = [], []
    spk_embs, prompt_toks, emo_vals = [], [], []

    for idx in indices:
        it = items[idx]
        text_list.append(it["text_tokens"])
        sp_list.append(it["speech_tokens"])

        if deterministic_pairs is not None:
            j = deterministic_pairs[idx]
        else:
            same = [k for k in by_style.get(it["style"], []) if k != idx]
            other = [k for k in pool_indices if k != idx]
            if same and rng.random() < 0.70:
                j = rng.choice(same)
            elif other:
                j = rng.choice(other)
            else:
                j = idx

        cond_it = items[j]
        spk_emb = cond_it["speaker_emb"]
        c_prompt = cond_it["cond_prompt"]
        e_val = it["emotion_val"]

        # 10% non-speaker CFG dropout: drop prompt/emotion, NEVER drop speaker_emb
        if cfg_drop_prob > 0.0 and rng.random() < cfg_drop_prob:
            c_prompt = torch.zeros_like(c_prompt)
            e_val = 0.50

        spk_embs.append(spk_emb)
        prompt_toks.append(c_prompt)
        emo_vals.append(e_val)

    max_t = max(t.size(0) for t in text_list)
    max_s = max(s.size(0) for s in sp_list)

    padded_text = torch.stack([
        F.pad(t, (0, max_t - t.size(0)), value=t3_hp.stop_text_token)
        for t in text_list
    ])
    padded_speech = torch.stack([
        F.pad(s, (0, max_s - s.size(0)), value=t3_hp.stop_speech_token)
        for s in sp_list
    ])
    text_lens = torch.tensor([t.size(0) for t in text_list], dtype=torch.long)
    speech_lens = torch.tensor([s.size(0) for s in sp_list], dtype=torch.long)

    shifted_text = padded_text[:, 1:].contiguous()
    t_ar = torch.arange(shifted_text.size(1))[None]
    labels_text = shifted_text.masked_fill(t_ar >= (text_lens - 1).clamp(min=0)[:, None], -100)

    shifted_speech = padded_speech[:, 1:].contiguous()
    s_ar = torch.arange(shifted_speech.size(1))[None]
    labels_speech = shifted_speech.masked_fill(s_ar >= (speech_lens - 1).clamp(min=0)[:, None], -100)

    return {
        "text_tokens": padded_text,
        "text_token_lens": text_lens,
        "speech_tokens": padded_speech,
        "speech_token_lens": speech_lens,
        "labels_text": labels_text,
        "labels_speech": labels_speech,
        "speaker_emb": torch.stack(spk_embs),
        "cond_prompt": torch.stack(prompt_toks),
        "emotion_adv": torch.tensor(emo_vals, dtype=torch.float32).view(-1, 1, 1),
    }


def compute_batch_loss(t3, batch: dict, device: torch.device, T3Cond):
    t3_cond = T3Cond(
        speaker_emb=batch["speaker_emb"].to(device),
        cond_prompt_speech_tokens=batch["cond_prompt"].to(device),
        cond_prompt_speech_emb=None,
        emotion_adv=batch["emotion_adv"].to(device),
    )
    out = t3.forward(
        t3_cond=t3_cond,
        text_tokens=batch["text_tokens"].to(device),
        text_token_lens=batch["text_token_lens"].to(device),
        speech_tokens=batch["speech_tokens"].to(device),
        speech_token_lens=batch["speech_token_lens"].to(device),
        training=True,
    )
    logits_t = out.text_logits[:, :-1, :].contiguous()
    logits_s = out.speech_logits[:, :-1, :].contiguous()
    loss_text = F.cross_entropy(logits_t.transpose(1, 2), batch["labels_text"].to(device), ignore_index=-100)
    loss_speech = F.cross_entropy(logits_s.transpose(1, 2), batch["labels_speech"].to(device), ignore_index=-100)
    loss_opt = loss_speech + LOSS_TEXT_WEIGHT * loss_text
    return loss_text, loss_speech, loss_opt


@torch.no_grad()
def evaluate_subset(t3, indices, items, pool_indices, by_style, det_pairs, batch_size, t3_hp, device, amp_dtype, T3Cond):
    if not indices:
        return 0.0, 0.0, 0.0
    t3.eval()
    rng = random.Random(SEED)
    lt_list, ls_list, lopt_list = [], [], []
    for i in range(0, len(indices), batch_size):
        chunk = indices[i : i + batch_size]
        batch = collate_cross_utterance(
            chunk, items, pool_indices, by_style, t3_hp, rng, deterministic_pairs=det_pairs, cfg_drop_prob=0.0
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lt, ls, lopt = compute_batch_loss(t3, batch, device, T3Cond)
        lt_list.append(float(lt.item()))
        ls_list.append(float(ls.item()))
        lopt_list.append(float(lopt.item()))
    return float(np.mean(lt_list)), float(np.mean(ls_list)), float(np.mean(lopt_list))


def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    rows = [json.loads(line) for line in META_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    lex_data = json.loads(LEXICON_PATH.read_text(encoding="utf-8")) if LEXICON_PATH.exists() else {}
    presets_data = json.loads(PRESETS_PATH.read_text(encoding="utf-8")) if PRESETS_PATH.exists() else {}
    print(f"=== TRAIN T3 V4 (LORA r={LORA_R} FROM V3.1, FROZEN é/É): {len(rows)} CLIPS ===", flush=True)

    from chatterbox.tts import ChatterboxTTS, punc_norm
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    device = torch.device("cuda")
    model = ChatterboxTTS.from_pretrained(device="cuda")
    if not DRIVE_V31_CKPT.exists():
        raise FileNotFoundError(f"Parent model missing: {DRIVE_V31_CKPT}")
    state = load_file(str(DRIVE_V31_CKPT), device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    inc = model.t3.load_state_dict(state, strict=False)
    if inc.missing_keys:
        raise RuntimeError(f"Parent v3.1 missing keys: {inc.missing_keys[:10]}")

    t3 = model.t3
    hp = t3.hp
    t3.float()

    orig_v31_keys = set(t3.state_dict().keys())
    orig_text_emb = t3.text_emb.weight.detach().float().cpu().clone()
    text_head = getattr(t3, "text_head", None)
    orig_text_head_w = text_head.weight.detach().float().cpu().clone() if (text_head is not None and getattr(text_head, "weight", None) is not None) else None

    tok_inner = model.tokenizer.tokenizer
    e_id = tok_inner.token_to_id("e")
    ea_id = tok_inner.token_to_id("é")
    E_id = tok_inner.token_to_id("E")
    EA_id = tok_inner.token_to_id("É")
    base_l2_ea_e = vec_l2(orig_text_emb[ea_id], orig_text_emb[e_id])
    print(f"V3.1_LOADED: keys={len(orig_v31_keys)} L2(é={ea_id}, e={e_id})={base_l2_ea_e}", flush=True)

    # Pre-tokenize dataset_v4 to RAM
    cond_samples = 6 * 16000
    prompt_len = int(hp.speech_cond_prompt_len)
    print("=== PRE-TOKENIZING DATASET V4 TO RAM ===", flush=True)
    items = []
    ea_count, EA_count = 0, 0
    with torch.no_grad():
        for r in rows:
            wav_16k, _ = librosa.load(r["wav_path"], sr=16000, mono=True)
            wav_16k = wav_16k.astype(np.float32)

            norm_txt = punc_norm(r["text"])
            raw_t = model.tokenizer.text_to_tokens(norm_txt).squeeze(0).detach().cpu().long()
            ea_count += int((raw_t == ea_id).sum().item())
            EA_count += int((raw_t == EA_id).sum().item())
            t_tok = F.pad(raw_t, (1, 0), value=hp.start_text_token)
            t_tok = F.pad(t_tok, (0, 1), value=hp.stop_text_token)
            if t_tok.size(0) > MAX_TEXT_LEN:
                t_tok = torch.cat([t_tok[: MAX_TEXT_LEN - 1], torch.tensor([hp.stop_text_token], dtype=torch.long)])

            raw_s_batch, s_lens = model.s3gen.tokenizer.forward([wav_16k])
            if raw_s_batch is None or s_lens is None:
                continue
            s_len_val = int(s_lens.squeeze(0).item())
            raw_s = raw_s_batch.squeeze(0)[:s_len_val].detach().cpu().long()
            s_tok = F.pad(raw_s, (1, 0), value=hp.start_speech_token)
            s_tok = F.pad(s_tok, (0, 1), value=hp.stop_speech_token)
            if s_tok.size(0) > MAX_SPEECH_LEN:
                s_tok = torch.cat([s_tok[: MAX_SPEECH_LEN - 1], torch.tensor([hp.stop_speech_token], dtype=torch.long)])

            spk_np = model.ve.embeds_from_wavs([wav_16k], sample_rate=16000)
            spk_emb = torch.from_numpy(spk_np[0]).float().cpu()

            cond_wav = wav_16k[:cond_samples]
            p_batch, _ = model.s3gen.tokenizer.forward([cond_wav], max_len=prompt_len)
            cond_prompt = torch.zeros(prompt_len, dtype=torch.long) if p_batch is None else pad_or_trim_cond(p_batch.squeeze(0).detach().cpu().long(), prompt_len)

            is_focus = bool(r.get("is_v4_new") or r.get("has_question") or r.get("has_exclamation") or r.get("has_etaling"))
            items.append({
                "id": r["id"],
                "source": r["source"],
                "style": r["style"],
                "is_v4_new": bool(r.get("is_v4_new", False)),
                "has_etaling": bool(r.get("has_etaling", False)),
                "is_focus": is_focus,
                "text_tokens": t_tok,
                "speech_tokens": s_tok,
                "speaker_emb": spk_emb,
                "cond_prompt": cond_prompt,
                "emotion_val": float(r.get("emotion_val", 0.50)),
            })

    print(f"Tokenized {len(items)} clips. é={ea_count}, É={EA_count}, total={ea_count+EA_count}", flush=True)
    model.ve.to("cpu")
    model.s3gen.to("cpu")
    torch.cuda.empty_cache()

    # Zero-leakage held-out split
    by_src: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_src.setdefault(it["source"], []).append(idx)

    train_idx: list[int] = []
    val_old_idx: list[int] = []
    val_v4_idx: list[int] = []
    buffer_dropped = 0

    for src, idxs in sorted(by_src.items()):
        if src in HELD_OUT_FULL_SOURCES:
            val_old_idx.extend(idxs)
        elif items[idxs[0]]["is_v4_new"]:
            n = len(idxs)
            n_val = max(2, int(round(n * 0.12)))
            if n <= n_val + 2:
                train_idx.extend(idxs)
            else:
                # Contiguous tail val + 1 buffer clip dropped
                val_v4_idx.extend(idxs[-n_val:])
                train_idx.extend(idxs[: -(n_val + 1)])
                buffer_dropped += 1
        else:
            train_idx.extend(idxs)

    val_all_idx = val_old_idx + val_v4_idx
    train_by_style: dict[str, list[int]] = {}
    for idx in train_idx:
        train_by_style.setdefault(items[idx]["style"], []).append(idx)
    val_by_style: dict[str, list[int]] = {}
    for idx in val_all_idx:
        val_by_style.setdefault(items[idx]["style"], []).append(idx)

    focus_train_idx = [idx for idx in train_idx if items[idx]["is_focus"]]
    det_val_pairs = {}
    for idx in val_all_idx:
        same = [k for k in val_by_style.get(items[idx]["style"], []) if k != idx]
        other = [k for k in val_all_idx if k != idx]
        det_val_pairs[idx] = same[0] if same else (other[0] if other else idx)

    print(
        f"SPLIT (ZERO-LEAKAGE): train={len(train_idx)} (focus={len(focus_train_idx)}), "
        f"val_all={len(val_all_idx)} (val_old_fullsrc={len(val_old_idx)}, val_v4_tail={len(val_v4_idx)}), "
        f"buffer_dropped={buffer_dropped}",
        flush=True,
    )

    # Inject LoRA
    wrapped_layers = inject_lora(t3)
    trainable_params = [p for p in t3.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in t3.parameters())
    print(f"LORA_INJECTED: layers={len(wrapped_layers)} trainable={n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.2f}%)", flush=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    batch_size = 4 if vram_gb >= 20.0 else 2
    grad_accum = 2 if batch_size == 4 else 4

    n_boost = int(round(0.35 * len(focus_train_idx)))
    eff_epoch_clips = len(train_idx) + n_boost
    steps_per_epoch = max(1, math.ceil(eff_epoch_clips / batch_size / grad_accum))
    total_opt_steps = steps_per_epoch * MAX_EPOCHS
    warmup_steps = max(4, int(0.10 * total_opt_steps))

    optimizer = torch.optim.AdamW(trainable_params, lr=BASE_LR, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return (MIN_LR / BASE_LR) + (1.0 - (MIN_LR / BASE_LR)) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = None if use_bf16 else torch.amp.GradScaler("cuda")

    print(
        f"GPU={gpu_name} ({vram_gb:.1f}GB) prec={'bf16' if use_bf16 else 'fp16'} "
        f"bs={batch_size}x{grad_accum} eff_clips/ep={eff_epoch_clips} lr={BASE_LR} steps/ep={steps_per_epoch}",
        flush=True,
    )

    # Baseline Epoch 0.0 (exact v3.1 because lora_B == 0)
    v0_all_t, v0_all_s, v0_all_opt = evaluate_subset(
        t3, val_all_idx, items, val_all_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    v0_v4_t, v0_v4_s, v0_v4_opt = evaluate_subset(
        t3, val_v4_idx, items, val_all_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    print(
        f"Ep 0.0 (v3.1 base): val_all_s={v0_all_s:.4f} (t={v0_all_t:.4f}) | val_v4_s={v0_v4_s:.4f} (t={v0_v4_t:.4f})",
        flush=True,
    )

    history = {
        "version": "v4",
        "parent_model": str(DRIVE_V31_CKPT),
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "lora_wrapped_layers": len(wrapped_layers),
        "trainable_params": n_trainable,
        "loss_text_weight": LOSS_TEXT_WEIGHT,
        "cfg_drop_prob": CFG_DROP_PROB,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "precision": "bf16" if use_bf16 else "fp16",
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "base_lr": BASE_LR,
        "min_lr": MIN_LR,
        "train_clips": len(train_idx),
        "val_all_clips": len(val_all_idx),
        "val_v4_clips": len(val_v4_idx),
        "base_l2_ea_e": base_l2_ea_e,
        "baseline_val": {
            "epoch": 0.0,
            "val_all_speech": round(v0_all_s, 5),
            "val_all_text": round(v0_all_t, 5),
            "val_v4_speech": round(v0_v4_s, 5),
            "val_v4_text": round(v0_v4_t, 5),
        },
        "eval_points": [],
    }

    best_all_s = float("inf")
    best_v4_s = float("inf")
    best_mid_s = float("inf")
    best_all_ep = 0.0
    best_v4_ep = 0.0
    best_mid_ep = 0.0
    candidates: dict[str, dict] = {}

    def save_candidate(role: str, path: Path, ep_f: float, all_s: float, all_t: float, v4_s: float, v4_t: float):
        merged = export_merged_t3_state_dict(t3, orig_v31_keys, orig_text_emb, orig_text_head_w)
        l2_now = vec_l2(merged["text_emb.weight"][ea_id], merged["text_emb.weight"][e_id])
        meta = {
            "model_name": "beng_t3_v4",
            "candidate_role": role,
            "version": "4.0.0",
            "parent_model": "beng_t3_v3_1.safetensors",
            "training_mode": f"lora_r{LORA_R}_frozen_text_emb_etaling",
            "epoch": f"{ep_f:.1f}",
            "val_all_speech": f"{all_s:.5f}",
            "val_all_text": f"{all_t:.5f}",
            "val_v4_speech": f"{v4_s:.5f}",
            "val_v4_text": f"{v4_t:.5f}",
            "l2_ea_vs_e": f"{l2_now:.6f}",
            "lexicon_version": str(lex_data.get("_version", "3.1.0")),
            "recommended_preset": "narator_hidup_v4",
            "training_date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        save_file(merged, str(path), metadata=meta)
        candidates[role] = {
            "role": role,
            "path": str(path),
            "epoch": ep_f,
            "val_all_speech": round(all_s, 5),
            "val_all_text": round(all_t, 5),
            "val_v4_speech": round(v4_s, 5),
            "val_v4_text": round(v4_t, 5),
            "l2_ea_vs_e": l2_now,
            "bytes": path.stat().st_size,
        }

    no_improve = 0
    stop_early = False
    train_rng = random.Random(SEED + 100)

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.time()
        ep_rng = random.Random(SEED + 200 + epoch)
        boost_sample = ep_rng.sample(focus_train_idx, n_boost) if n_boost > 0 and focus_train_idx else []
        order = train_idx[:] + boost_sample
        train_rng.shuffle(order)

        num_batches = math.ceil(len(order) / batch_size)
        mid_batch = max(1, num_batches // 2)
        eval_batches = {mid_batch: epoch - 0.5, num_batches: float(epoch)}

        t3.train()
        optimizer.zero_grad(set_to_none=True)
        tr_s, tr_t = [], []

        for b_idx in range(num_batches):
            chunk = order[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = collate_cross_utterance(
                chunk, items, train_idx, train_by_style, hp, train_rng, cfg_drop_prob=CFG_DROP_PROB
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lt, ls, lopt = compute_batch_loss(t3, batch, device, T3Cond)

            if not torch.isfinite(lopt):
                raise RuntimeError(f"Non-finite loss ep={epoch} b={b_idx}: s={ls.item()} t={lt.item()}")

            tr_s.append(float(ls.item()))
            tr_t.append(float(lt.item()))

            scaled = lopt / grad_accum
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == num_batches:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            step_num = b_idx + 1
            if step_num in eval_batches:
                ep_f = eval_batches[step_num]
                va_t, va_s, _ = evaluate_subset(
                    t3, val_all_idx, items, val_all_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
                )
                vv_t, vv_s, _ = evaluate_subset(
                    t3, val_v4_idx, items, val_all_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
                )
                cur_lr = float(optimizer.param_groups[0]["lr"])
                marks = []

                imp_all = va_s < best_all_s - 1e-4
                imp_v4 = vv_s < best_v4_s - 1e-4

                if imp_all:
                    best_all_s = va_s
                    best_all_ep = ep_f
                    save_candidate("cand_best_speech", CKPT_DIR / "cand_best_speech.safetensors", ep_f, va_s, va_t, vv_s, vv_t)
                    marks.append("BEST_ALL")
                if imp_v4:
                    best_v4_s = vv_s
                    best_v4_ep = ep_f
                    save_candidate("cand_best_v4_speech", CKPT_DIR / "cand_best_v4_speech.safetensors", ep_f, va_s, va_t, vv_s, vv_t)
                    marks.append("BEST_V4")
                if 2.0 <= ep_f <= 4.5 and vv_s < best_mid_s - 1e-4:
                    best_mid_s = vv_s
                    best_mid_ep = ep_f
                    save_candidate("cand_mid_ep", CKPT_DIR / "cand_mid_ep.safetensors", ep_f, va_s, va_t, vv_s, vv_t)
                    marks.append("BEST_MID")

                if imp_all or imp_v4:
                    no_improve = 0
                else:
                    no_improve += 1

                rec = {
                    "epoch": ep_f,
                    "train_loss_speech": round(float(np.mean(tr_s)), 5),
                    "train_loss_text": round(float(np.mean(tr_t)), 5),
                    "val_all_speech": round(va_s, 5),
                    "val_all_text": round(va_t, 5),
                    "val_v4_speech": round(vv_s, 5),
                    "val_v4_text": round(vv_t, 5),
                    "lr": cur_lr,
                    "sec_since_ep_start": round(time.time() - ep_t0, 1),
                    "marks": marks,
                }
                history["eval_points"].append(rec)
                tag = f" [{'|'.join(marks)}]" if marks else f" (no_imp={no_improve}/{PATIENCE_HALF_EPOCHS})"
                print(
                    f"Ep {ep_f:3.1f}: tr_s={rec['train_loss_speech']:.4f} val_all_s={va_s:.4f} "
                    f"val_v4_s={vv_s:.4f} lr={cur_lr:.2e}{tag}",
                    flush=True,
                )
                tr_s, tr_t = [], []
                t3.train()

                if no_improve >= PATIENCE_HALF_EPOCHS and ep_f >= 2.0:
                    print(f"Early stopping at ep={ep_f:.1f} (best_all={best_all_ep}, best_v4={best_v4_ep}).", flush=True)
                    stop_early = True
                    break
        if stop_early:
            break

    # Deduplicate candidates that came from the exact same epoch
    unique_cands = []
    seen_ep = set()
    for role in ("cand_best_v4_speech", "cand_best_speech", "cand_mid_ep"):
        if role in candidates and candidates[role]["epoch"] not in seen_ep:
            unique_cands.append(candidates[role])
            seen_ep.add(candidates[role]["epoch"])

    history["best_all_ep"] = best_all_ep
    history["best_all_speech"] = round(best_all_s, 5)
    history["best_v4_ep"] = best_v4_ep
    history["best_v4_speech"] = round(best_v4_s, 5)
    history["best_mid_ep"] = best_mid_ep
    history["unique_candidates"] = unique_cands
    history["total_train_sec"] = round(time.time() - t0, 2)

    (CKPT_DIR / "cand_meta_v4.json").write_text(
        json.dumps({"baseline_v31": history["baseline_val"], "candidates": unique_cands}, indent=2),
        encoding="utf-8",
    )
    hist_local = OUT_DIR / "training_history_v4.json"
    hist_local.write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil.copy2(hist_local, DRIVE_MODELS_DIR / "training_history_v4.json")

    print(
        f"CHECKPOINT_V4_CANDIDATES_SAVED: count={len(unique_cands)} "
        f"best_all_ep={best_all_ep} ({best_all_s:.4f}), best_v4_ep={best_v4_ep} ({best_v4_s:.4f}), "
        f"elapsed={history['total_train_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
