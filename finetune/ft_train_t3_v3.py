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
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

META_PATH = Path("/content/dataset_v3/metadata.jsonl")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
OUT_DIR = Path("/content/out_ft_v3")
CKPT_DIR = Path("/content/ckpt_v3")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_V2_CKPT = DRIVE_MODELS_DIR / "beng_t3_v2.safetensors"
DRIVE_FALLBACK_CKPT = DRIVE_MODELS_DIR / "beng_t3_v3.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_MAP = {"tenang": 0.35, "natural": 0.50, "tanya": 0.62, "tegas": 0.74}
SEED = 42
MAX_TEXT_LEN = 256
MAX_SPEECH_LEN = 800
MAX_EPOCHS = 14
PATIENCE = 4
BASE_LR = 5e-6
MIN_LR = 4e-7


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
        spk_embs.append(cond_it["speaker_emb"])
        prompt_toks.append(cond_it["cond_prompt"])
        emo_vals.append(it["emotion_val"])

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
    return loss_text, loss_speech, loss_text + loss_speech


@torch.no_grad()
def evaluate(t3, val_indices, items, val_by_style, det_pairs, batch_size, t3_hp, device, amp_dtype, T3Cond):
    t3.eval()
    rng = random.Random(SEED)
    losses_t, losses_s, losses_tot = [], [], []
    for i in range(0, len(val_indices), batch_size):
        chunk = val_indices[i : i + batch_size]
        batch = collate_cross_utterance(
            chunk, items, val_indices, val_by_style, t3_hp, rng, deterministic_pairs=det_pairs
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lt, ls, ltot = compute_batch_loss(t3, batch, device, T3Cond)
        losses_t.append(float(lt.item()))
        losses_s.append(float(ls.item()))
        losses_tot.append(float(ltot.item()))
    vt = float(np.mean(losses_t))
    vs = float(np.mean(losses_s))
    vtot = float(np.mean(losses_tot))
    vscore = vs + 0.5 * vt
    return vt, vs, vtot, vscore


def build_safetensors_metadata(
    tag: str,
    epoch: int,
    vt: float,
    vs: float,
    vtot: float,
    vscore: float,
    n_train: int,
    n_val: int,
    etaling_tokens_seen: int,
    lex_data: dict,
    presets_data: dict,
) -> dict[str, str]:
    phonetic_rules = lex_data.get("phonetic_rules", {})
    return {
        "model_name": "beng_t3_v3",
        "candidate_role": tag,
        "version": "3.0.0",
        "parent_model": "beng_t3_v2.safetensors",
        "etaling_token_init": "e->é(402), E->É(370)",
        "etaling_tokens_in_dataset": str(etaling_tokens_seen),
        "epoch": str(epoch),
        "val_loss_text": f"{vt:.5f}",
        "val_loss_speech": f"{vs:.5f}",
        "val_loss_total": f"{vtot:.5f}",
        "val_score": f"{vscore:.5f}",
        "train_clips": str(n_train),
        "val_clips": str(n_val),
        "lexicon_version": str(lex_data.get("_version", "3.0.0")),
        "phonetic_rules_summary": json.dumps(phonetic_rules, ensure_ascii=False),
        "recommended_presets_json": json.dumps(presets_data.get("presets", {}), ensure_ascii=False),
        "training_date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    rows = [json.loads(line) for line in META_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    lex_data = json.loads(LEXICON_PATH.read_text(encoding="utf-8")) if LEXICON_PATH.exists() else {}
    presets_data = json.loads(PRESETS_PATH.read_text(encoding="utf-8")) if PRESETS_PATH.exists() else {}
    print(f"=== TRAIN T3 V3 (WARM-START FROM V2 + EXPLICIT é TALING): {len(rows)} CLIPS ===", flush=True)

    from chatterbox.tts import ChatterboxTTS, punc_norm
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    device = torch.device("cuda")
    model = ChatterboxTTS.from_pretrained(device="cuda")
    if not DRIVE_V2_CKPT.exists():
        raise FileNotFoundError(f"Parent model missing: {DRIVE_V2_CKPT}")
    state = load_file(str(DRIVE_V2_CKPT), device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    model.t3.load_state_dict(state, strict=False)

    t3 = model.t3
    hp = t3.hp

    # Warm-initialize é (402) and É (370) from e and E so gradients start aligned
    tok_inner = model.tokenizer.tokenizer
    e_id = tok_inner.token_to_id("e")
    ea_id = tok_inner.token_to_id("é")
    E_id = tok_inner.token_to_id("E")
    EA_id = tok_inner.token_to_id("É")
    if None in (e_id, ea_id, E_id, EA_id):
        raise RuntimeError(f"Tokenizer missing required e/é tokens: e={e_id} é={ea_id} E={E_id} É={EA_id}")

    with torch.no_grad():
        t3.text_emb.weight[ea_id].copy_(t3.text_emb.weight[e_id])
        t3.text_emb.weight[EA_id].copy_(t3.text_emb.weight[E_id])
        text_head = getattr(t3, "text_head", None)
        if text_head is not None and hasattr(text_head, "weight"):
            text_head.weight[ea_id].copy_(text_head.weight[e_id])
            text_head.weight[EA_id].copy_(text_head.weight[E_id])
            if getattr(text_head, "bias", None) is not None:
                text_head.bias[ea_id].copy_(text_head.bias[e_id])
                text_head.bias[EA_id].copy_(text_head.bias[E_id])
    print(f"WARM_INIT_ETALING_OK: e={e_id}->é={ea_id}, E={E_id}->É={EA_id}", flush=True)

    cond_samples = 6 * 16000
    prompt_len = int(hp.speech_cond_prompt_len)

    print("=== PRE-TOKENIZING DATASET V3 TO RAM ===", flush=True)
    items = []
    ea_token_count = 0
    EA_token_count = 0
    with torch.no_grad():
        for r in rows:
            wav_16k, _ = librosa.load(r["wav_path"], sr=16000, mono=True)
            wav_16k = wav_16k.astype(np.float32)

            norm_txt = punc_norm(r["text"])
            raw_t = model.tokenizer.text_to_tokens(norm_txt).squeeze(0).detach().cpu().long()
            ea_token_count += int((raw_t == ea_id).sum().item())
            EA_token_count += int((raw_t == EA_id).sum().item())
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
            if p_batch is None:
                cond_prompt = torch.zeros(prompt_len, dtype=torch.long)
            else:
                cond_prompt = pad_or_trim_cond(p_batch.squeeze(0).detach().cpu().long(), prompt_len)

            is_focus = bool(
                r.get("has_etaling")
                or r.get("is_v2_phonetic")
                or r.get("has_question")
                or r.get("has_exclamation")
                or r.get("has_reduplication")
            )
            items.append({
                "id": r["id"],
                "style": r["style"],
                "is_v2_phonetic": bool(r.get("is_v2_phonetic", False)),
                "has_etaling": bool(r.get("has_etaling", False)),
                "is_focus": is_focus,
                "text_tokens": t_tok,
                "speech_tokens": s_tok,
                "speaker_emb": spk_emb,
                "cond_prompt": cond_prompt,
                "emotion_val": EMOTION_MAP.get(r["style"], 0.50),
            })

    total_etaling_tokens = ea_token_count + EA_token_count
    print(
        f"Tokenized {len(items)} clips. ETALING_TOKENS: é({ea_id})={ea_token_count}, É({EA_id})={EA_token_count}, total={total_etaling_tokens}",
        flush=True,
    )
    if total_etaling_tokens < 50:
        print(f"GAGAL_REPLAN: Too few e-taling tokens ({total_etaling_tokens})", flush=True)
        return 1

    model.ve.to("cpu")
    model.s3gen.to("cpu")
    torch.cuda.empty_cache()

    split_rng = random.Random(SEED)
    strata: dict[tuple[str, bool], list[int]] = {}
    for idx, it in enumerate(items):
        strata.setdefault((it["style"], it["has_etaling"]), []).append(idx)

    train_idx, val_idx = [], []
    for _, idxs in sorted(strata.items()):
        shuffled = idxs[:]
        split_rng.shuffle(shuffled)
        if len(shuffled) <= 1:
            train_idx.extend(shuffled)
            continue
        n_val = max(1, int(round(len(shuffled) * 0.10)))
        if n_val >= len(shuffled):
            n_val = len(shuffled) - 1
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])

    train_by_style: dict[str, list[int]] = {}
    for idx in train_idx:
        train_by_style.setdefault(items[idx]["style"], []).append(idx)
    val_by_style: dict[str, list[int]] = {}
    for idx in val_idx:
        val_by_style.setdefault(items[idx]["style"], []).append(idx)

    focus_train_idx = [idx for idx in train_idx if items[idx]["is_focus"]]
    etaling_val_count = sum(1 for idx in val_idx if items[idx]["has_etaling"])

    det_val_pairs = {}
    for idx in val_idx:
        same = [k for k in val_by_style.get(items[idx]["style"], []) if k != idx]
        other = [k for k in val_idx if k != idx]
        det_val_pairs[idx] = same[0] if same else (other[0] if other else idx)

    print(
        f"Split: train={len(train_idx)} (focus_pool={len(focus_train_idx)}), "
        f"val={len(val_idx)} (etaling_in_val={etaling_val_count})",
        flush=True,
    )

    t3.float()
    for p in model.ve.parameters():
        p.requires_grad = False
    for p in model.s3gen.parameters():
        p.requires_grad = False
    for p in t3.parameters():
        p.requires_grad = True
    if getattr(t3.cond_enc, "emotion_adv_fc", None) is not None:
        for p in t3.cond_enc.emotion_adv_fc.parameters():
            p.requires_grad = False
        print("Frozen t3.cond_enc.emotion_adv_fc to preserve exaggeration control.", flush=True)

    trainable_params = [p for p in t3.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    batch_size = 4 if vram_gb >= 20.0 else 2
    grad_accum = 2 if batch_size == 4 else 4

    n_boost = int(round(0.45 * len(focus_train_idx)))
    eff_epoch_clips = len(train_idx) + n_boost
    steps_per_epoch = max(1, math.ceil(eff_epoch_clips / batch_size / grad_accum))
    total_opt_steps = steps_per_epoch * MAX_EPOCHS
    warmup_steps = max(3, int(0.10 * total_opt_steps))

    optimizer = torch.optim.AdamW(trainable_params, lr=BASE_LR, weight_decay=0.02, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return (MIN_LR / BASE_LR) + (1.0 - (MIN_LR / BASE_LR)) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = None if use_bf16 else torch.amp.GradScaler("cuda")

    print(
        f"GPU={gpu_name} ({vram_gb:.1f}GB) precision={'bf16' if use_bf16 else 'fp16'} "
        f"bs={batch_size}x{grad_accum} eff_clips/ep={eff_epoch_clips} lr={BASE_LR} steps/ep={steps_per_epoch}",
        flush=True,
    )

    val0_t, val0_s, val0_tot, val0_score = evaluate(
        t3, val_idx, items, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    print(
        f"Epoch  0 (v2 warm-init baseline): val_text={val0_t:.4f} val_speech={val0_s:.4f} "
        f"val_total={val0_tot:.4f} val_score={val0_score:.4f}",
        flush=True,
    )

    history = {
        "version": "v3",
        "parent_model": str(DRIVE_V2_CKPT),
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "precision": "bf16" if use_bf16 else "fp16",
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "base_lr": BASE_LR,
        "min_lr": MIN_LR,
        "weight_decay": 0.02,
        "train_clips": len(train_idx),
        "focus_boost_per_epoch": n_boost,
        "val_clips": len(val_idx),
        "etaling_in_val": etaling_val_count,
        "etaling_tokens_seen": total_etaling_tokens,
        "trainable_params": n_params,
        "baseline_val": {
            "epoch": 0,
            "val_loss_text": round(val0_t, 5),
            "val_loss_speech": round(val0_s, 5),
            "val_loss_total": round(val0_tot, 5),
            "val_score": round(val0_score, 5),
        },
        "epochs": [],
    }

    # Always save at least Epoch 1+ trained with é tokens
    best_score = float("inf")
    best_total = float("inf")
    best_speech = float("inf")
    best_epoch_score = 0
    best_epoch_total = 0
    best_epoch_speech = 0

    candidates: dict[str, dict] = {}

    def save_candidate(role: str, path: Path, ep: int, vt: float, vs: float, vtot: float, vsc: float):
        cpu_state = {k: v.detach().to("cpu", dtype=torch.float16).contiguous() for k, v in t3.state_dict().items()}
        meta = build_safetensors_metadata(
            role, ep, vt, vs, vtot, vsc, len(train_idx), len(val_idx), total_etaling_tokens, lex_data, presets_data
        )
        save_file(cpu_state, str(path), metadata=meta)
        candidates[role] = {
            "role": role,
            "path": str(path),
            "epoch": ep,
            "val_loss_text": round(vt, 5),
            "val_loss_speech": round(vs, 5),
            "val_loss_total": round(vtot, 5),
            "val_score": round(vsc, 5),
        }

    no_improve = 0
    train_rng = random.Random(SEED + 100)

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.time()
        t3.train()
        ep_rng = random.Random(SEED + 200 + epoch)
        boost_sample = ep_rng.sample(focus_train_idx, n_boost) if n_boost > 0 and focus_train_idx else []
        order = train_idx[:] + boost_sample
        train_rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        tr_t, tr_s, tr_tot = [], [], []
        num_batches = math.ceil(len(order) / batch_size)

        for b_idx in range(num_batches):
            chunk = order[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = collate_cross_utterance(chunk, items, train_idx, train_by_style, hp, train_rng)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lt, ls, ltot = compute_batch_loss(t3, batch, device, T3Cond)

            if not torch.isfinite(ltot):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} batch={b_idx}: text={lt.item()} speech={ls.item()}")

            tr_t.append(float(lt.item()))
            tr_s.append(float(ls.item()))
            tr_tot.append(float(ltot.item()))

            scaled = ltot / grad_accum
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

        vt, vs, vtot, vscore = evaluate(
            t3, val_idx, items, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])

        marks = []
        imp_score = vscore < best_score - 1e-4
        imp_total = vtot < best_total - 1e-4
        imp_speech = vs < best_speech - 1e-4

        if imp_score:
            best_score = vscore
            best_epoch_score = epoch
            save_candidate("best_score", CKPT_DIR / "cand_best_score.safetensors", epoch, vt, vs, vtot, vscore)
            marks.append("BEST_SCORE")
        if imp_total:
            best_total = vtot
            best_epoch_total = epoch
            save_candidate("best_total", CKPT_DIR / "cand_best_total.safetensors", epoch, vt, vs, vtot, vscore)
            marks.append("BEST_TOTAL")
        if imp_speech:
            best_speech = vs
            best_epoch_speech = epoch
            save_candidate("best_speech", CKPT_DIR / "cand_best_speech.safetensors", epoch, vt, vs, vtot, vscore)
            marks.append("BEST_SPEECH")

        if imp_score or imp_speech:
            no_improve = 0
        else:
            no_improve += 1

        tag = f" [{' | '.join(marks)}]" if marks else f" (no_improve={no_improve}/{PATIENCE})"
        ep_rec = {
            "epoch": epoch,
            "train_loss_text": round(float(np.mean(tr_t)), 5),
            "train_loss_speech": round(float(np.mean(tr_s)), 5),
            "train_loss_total": round(float(np.mean(tr_tot)), 5),
            "val_loss_text": round(vt, 5),
            "val_loss_speech": round(vs, 5),
            "val_loss_total": round(vtot, 5),
            "val_score": round(vscore, 5),
            "lr": cur_lr,
            "sec": round(time.time() - ep_t0, 2),
            "marks": marks,
        }
        history["epochs"].append(ep_rec)
        print(
            f"Epoch {epoch:2d}: tr_s={ep_rec['train_loss_speech']:.4f} "
            f"val_t={vt:.4f} val_s={vs:.4f} val_tot={vtot:.4f} val_score={vscore:.4f} "
            f"lr={cur_lr:.2e} ({ep_rec['sec']}s){tag}",
            flush=True,
        )

        if no_improve >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch} (best_speech_ep={best_epoch_speech}, best_score_ep={best_epoch_score}).", flush=True)
            break

    history["best_epoch_score"] = best_epoch_score
    history["best_epoch_total"] = best_epoch_total
    history["best_epoch_speech"] = best_epoch_speech
    history["best_val_score"] = round(best_score, 5)
    history["best_val_total"] = round(best_total, 5)
    history["best_val_speech"] = round(best_speech, 5)
    history["total_train_sec"] = round(time.time() - t0, 2)

    cand_meta_path = CKPT_DIR / "cand_meta.json"
    cand_meta_path.write_text(json.dumps({"candidates": list(candidates.values())}, indent=2), encoding="utf-8")

    fallback_key = "best_speech" if "best_speech" in candidates else "best_score"
    fallback_src = Path(candidates[fallback_key]["path"])
    shutil.copy2(fallback_src, DRIVE_FALLBACK_CKPT)
    drv_size = DRIVE_FALLBACK_CKPT.stat().st_size if DRIVE_FALLBACK_CKPT.exists() else 0

    hist_local = OUT_DIR / "training_history_v3.json"
    hist_local.write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil.copy2(hist_local, DRIVE_MODELS_DIR / "training_history_v3.json")

    print(
        f"CHECKPOINT_V3_CANDIDATES_SAVED: best_score_ep={best_epoch_score} (score={best_score:.4f}), "
        f"best_total_ep={best_epoch_total} (tot={best_total:.4f}), "
        f"best_speech_ep={best_epoch_speech} (s={best_speech:.4f}), "
        f"drive_fallback_bytes={drv_size} ({drv_size/1e6:.1f} MB), elapsed={history['total_train_sec']}s",
        flush=True,
    )
    if drv_size < 500_000_000:
        print(f"GAGAL: Drive checkpoint smaller than expected ({drv_size} bytes)", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
