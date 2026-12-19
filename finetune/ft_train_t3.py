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
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

META_PATH = Path("/content/dataset/metadata.jsonl")
OUT_DIR = Path("/content/out_ft_eval")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
LOCAL_CKPT = Path("/content/beng_t3_v1.safetensors")
DRIVE_CKPT = DRIVE_MODELS_DIR / "beng_t3_v1.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_MAP = {"tenang": 0.35, "natural": 0.50, "tegas": 0.72}
SEED = 42
MAX_TEXT_LEN = 256
MAX_SPEECH_LEN = 800
MAX_EPOCHS = 12
PATIENCE = 3
BASE_LR = 1e-5
MIN_LR = 1e-6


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

    # Cross-utterance conditioning => zero leakage, so supervise all valid speech tokens [1:]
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
    text_tokens = batch["text_tokens"].to(device)
    text_lens = batch["text_token_lens"].to(device)
    speech_tokens = batch["speech_tokens"].to(device)
    speech_lens = batch["speech_token_lens"].to(device)
    labels_text = batch["labels_text"].to(device)
    labels_speech = batch["labels_speech"].to(device)

    out = t3.forward(
        t3_cond=t3_cond,
        text_tokens=text_tokens,
        text_token_lens=text_lens,
        speech_tokens=speech_tokens,
        speech_token_lens=speech_lens,
        training=True,
    )
    logits_t = out.text_logits[:, :-1, :].contiguous()
    logits_s = out.speech_logits[:, :-1, :].contiguous()
    loss_text = F.cross_entropy(logits_t.transpose(1, 2), labels_text, ignore_index=-100)
    loss_speech = F.cross_entropy(logits_s.transpose(1, 2), labels_speech, ignore_index=-100)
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
    return float(np.mean(losses_t)), float(np.mean(losses_s)), float(np.mean(losses_tot))


def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    rows = [json.loads(line) for line in META_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"=== TRAIN T3: {len(rows)} CLIPS LOADED ===", flush=True)

    from chatterbox.tts import ChatterboxTTS, punc_norm
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    device = torch.device("cuda")
    model = ChatterboxTTS.from_pretrained(device="cuda")
    ckpt_path = hf_hub_download("grandhigh/Chatterbox-TTS-Indonesian", "t3_cfg.safetensors")
    state = load_file(ckpt_path, device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    model.t3.load_state_dict(state, strict=False)

    t3 = model.t3
    hp = t3.hp
    cond_samples = 6 * 16000
    prompt_len = int(hp.speech_cond_prompt_len)

    print("=== PRE-TOKENIZING DATASET TO RAM ===", flush=True)
    items = []
    with torch.no_grad():
        for r in rows:
            wav_16k, _ = librosa.load(r["wav_path"], sr=16000, mono=True)
            wav_16k = wav_16k.astype(np.float32)

            norm_txt = punc_norm(r["text"])
            raw_t = model.tokenizer.text_to_tokens(norm_txt).squeeze(0).detach().cpu().long()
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

            items.append({
                "id": r["id"],
                "style": r["style"],
                "text_tokens": t_tok,
                "speech_tokens": s_tok,
                "speaker_emb": spk_emb,
                "cond_prompt": cond_prompt,
                "emotion_val": EMOTION_MAP.get(r["style"], 0.50),
            })

    print(f"Tokenized {len(items)} clips cleanly. Offloading VE & S3Gen to CPU.", flush=True)
    model.ve.to("cpu")
    model.s3gen.to("cpu")
    torch.cuda.empty_cache()

    # Stratified 90/10 train/val split
    split_rng = random.Random(SEED)
    by_style_all: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_style_all.setdefault(it["style"], []).append(idx)

    train_idx, val_idx = [], []
    for st, idxs in sorted(by_style_all.items()):
        shuffled = idxs[:]
        split_rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * 0.10)))
        if len(shuffled) <= 2:
            n_val = 1
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])

    train_by_style: dict[str, list[int]] = {}
    for idx in train_idx:
        train_by_style.setdefault(items[idx]["style"], []).append(idx)
    val_by_style: dict[str, list[int]] = {}
    for idx in val_idx:
        val_by_style.setdefault(items[idx]["style"], []).append(idx)

    det_val_pairs = {}
    for idx in val_idx:
        same = [k for k in val_by_style.get(items[idx]["style"], []) if k != idx]
        other = [k for k in val_idx if k != idx]
        det_val_pairs[idx] = same[0] if same else (other[0] if other else idx)

    print(f"Split: train={len(train_idx)} clips, val={len(val_idx)} clips", flush=True)

    # Keep T3 in FP32 master weights + AMP autocast; freeze emotion_adv_fc to preserve exaggeration slider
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

    steps_per_epoch = max(1, math.ceil(len(train_idx) / batch_size / grad_accum))
    total_opt_steps = steps_per_epoch * MAX_EPOCHS
    warmup_steps = max(2, int(0.10 * total_opt_steps))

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
        f"GPU={gpu_name} ({vram_gb:.1f}GB) precision={'bf16' if use_bf16 else 'fp16'} "
        f"bs={batch_size}x{grad_accum} trainable={n_params/1e6:.1f}M steps/ep={steps_per_epoch}",
        flush=True,
    )

    val0_t, val0_s, val0_tot = evaluate(
        t3, val_idx, items, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    print(f"Epoch  0 (baseline): val_text={val0_t:.4f} val_speech={val0_s:.4f} val_total={val0_tot:.4f}", flush=True)

    history = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "precision": "bf16" if use_bf16 else "fp16",
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": BASE_LR,
        "train_clips": len(train_idx),
        "val_clips": len(val_idx),
        "trainable_params": n_params,
        "baseline_val": {
            "epoch": 0,
            "val_loss_text": round(val0_t, 5),
            "val_loss_speech": round(val0_s, 5),
            "val_loss_total": round(val0_tot, 5),
        },
        "epochs": [],
    }

    best_val_speech = val0_s
    best_epoch = 0
    best_state = {k: v.detach().to("cpu", dtype=torch.float16).contiguous() for k, v in t3.state_dict().items()}
    no_improve = 0
    train_rng = random.Random(SEED + 100)

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.time()
        t3.train()
        order = train_idx[:]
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

        vt, vs, vtot = evaluate(
            t3, val_idx, items, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])
        improved = vs < best_val_speech - 1e-4
        if improved:
            best_val_speech = vs
            best_epoch = epoch
            best_state = {k: v.detach().to("cpu", dtype=torch.float16).contiguous() for k, v in t3.state_dict().items()}
            no_improve = 0
            tag = " *BEST*"
        else:
            no_improve += 1
            tag = f" (no_improve={no_improve}/{PATIENCE})"

        ep_rec = {
            "epoch": epoch,
            "train_loss_text": round(float(np.mean(tr_t)), 5),
            "train_loss_speech": round(float(np.mean(tr_s)), 5),
            "train_loss_total": round(float(np.mean(tr_tot)), 5),
            "val_loss_text": round(vt, 5),
            "val_loss_speech": round(vs, 5),
            "val_loss_total": round(vtot, 5),
            "lr": cur_lr,
            "sec": round(time.time() - ep_t0, 2),
            "is_best": improved,
        }
        history["epochs"].append(ep_rec)
        print(
            f"Epoch {epoch:2d}: train_s={ep_rec['train_loss_speech']:.4f} "
            f"val_t={vt:.4f} val_s={vs:.4f} val_tot={vtot:.4f} "
            f"lr={cur_lr:.2e} ({ep_rec['sec']}s){tag}",
            flush=True,
        )

        if no_improve >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).", flush=True)
            break

    history["best_epoch"] = best_epoch
    history["best_val_loss_speech"] = round(best_val_speech, 5)
    history["total_train_sec"] = round(time.time() - t0, 2)

    save_file(best_state, str(LOCAL_CKPT))
    shutil.copy2(LOCAL_CKPT, DRIVE_CKPT)
    drv_size = DRIVE_CKPT.stat().st_size if DRIVE_CKPT.exists() else 0

    hist_local = OUT_DIR / "training_history.json"
    hist_local.write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil.copy2(hist_local, DRIVE_MODELS_DIR / "training_history_v1.json")

    print(
        f"CHECKPOINT_SAVED: best_epoch={best_epoch} best_val_s={best_val_speech:.4f} "
        f"drive_bytes={drv_size} ({drv_size/1e6:.1f} MB) elapsed={history['total_train_sec']}s",
        flush=True,
    )
    if drv_size < 500_000_000:
        print(f"GAGAL: Drive checkpoint smaller than expected ({drv_size} bytes)", flush=True)
        return 1
    if best_epoch == 0:
        print("GAGAL: Validation loss speech never improved past epoch 0 baseline", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
