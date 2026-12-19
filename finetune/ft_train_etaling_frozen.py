import datetime
import hashlib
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
OUT_DIR = Path("/content/out_ft_v3_1")
CKPT_DIR = Path("/content/ckpt_v3_1")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_V3_CKPT = DRIVE_MODELS_DIR / "beng_t3_v3.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

EMOTION_MAP = {"tenang": 0.35, "natural": 0.50, "tanya": 0.62, "tegas": 0.74}
SEED = 42
MAX_TEXT_LEN = 256
MAX_SPEECH_LEN = 800
MAX_EPOCHS = 35
PATIENCE = 8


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
    loss_opt = loss_speech + 0.05 * loss_text
    return loss_text, loss_speech, loss_opt


@torch.no_grad()
def evaluate_subset(t3, indices, items, pool_indices, by_style, det_pairs, batch_size, t3_hp, device, amp_dtype, T3Cond):
    if not indices:
        return 0.0, 0.0, 0.0
    t3.eval()
    rng = random.Random(SEED)
    losses_t, losses_s, losses_opt = [], [], []
    for i in range(0, len(indices), batch_size):
        chunk = indices[i : i + batch_size]
        batch = collate_cross_utterance(
            chunk, items, pool_indices, by_style, t3_hp, rng, deterministic_pairs=det_pairs
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lt, ls, lopt = compute_batch_loss(t3, batch, device, T3Cond)
        losses_t.append(float(lt.item()))
        losses_s.append(float(ls.item()))
        losses_opt.append(float(lopt.item()))
    return float(np.mean(losses_t)), float(np.mean(losses_s)), float(np.mean(losses_opt))


def vec_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.detach().float().cpu()
    bf = b.detach().float().cpu()
    l2 = float(torch.norm(af - bf, p=2).item())
    denom = float((torch.norm(af, p=2) * torch.norm(bf, p=2)).item())
    cos = float(torch.dot(af, bf).item() / denom) if denom > 0 else 0.0
    return {"l2_dist": round(l2, 6), "cos_sim": round(cos, 6)}


def tensor_digest(t: torch.Tensor) -> str:
    arr = t.detach().to("cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def snapshot_frozen_digests(t3, editable_names: set[str]) -> dict[str, str]:
    digests = {}
    for name, p in t3.named_parameters():
        if name not in editable_names:
            digests[name] = tensor_digest(p)
    return digests


def snapshot_editable_cpu(t3) -> dict[str, torch.Tensor]:
    snap = {"text_emb.weight": t3.text_emb.weight.detach().to("cpu", dtype=torch.float32).clone()}
    text_head = getattr(t3, "text_head", None)
    if text_head is not None and hasattr(text_head, "weight") and text_head.weight is not None:
        snap["text_head.weight"] = text_head.weight.detach().to("cpu", dtype=torch.float32).clone()
        if getattr(text_head, "bias", None) is not None:
            snap["text_head.bias"] = text_head.bias.detach().to("cpu", dtype=torch.float32).clone()
    return snap


def restore_editable_from_cpu(t3, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        t3.text_emb.weight.copy_(snap["text_emb.weight"].to(device=t3.text_emb.weight.device, dtype=t3.text_emb.weight.dtype))
        text_head = getattr(t3, "text_head", None)
        if text_head is not None and "text_head.weight" in snap:
            text_head.weight.copy_(snap["text_head.weight"].to(device=text_head.weight.device, dtype=text_head.weight.dtype))
        if text_head is not None and "text_head.bias" in snap and getattr(text_head, "bias", None) is not None:
            text_head.bias.copy_(snap["text_head.bias"].to(device=text_head.bias.device, dtype=text_head.bias.dtype))


def verify_frozen_invariant(
    t3,
    orig_v3_editable: dict[str, torch.Tensor],
    frozen_digests: dict[str, str],
    editable_names: set[str],
    allowed_rows: list[int],
) -> dict:
    # 1. Verify every non-editable parameter is bit-for-bit identical
    changed_frozen = []
    for name, p in t3.named_parameters():
        if name not in editable_names:
            if tensor_digest(p) != frozen_digests[name]:
                changed_frozen.append(name)

    # 2. Verify every non-allowed row in editable tensors has max_abs_diff == 0.0
    max_non_target_diff = {}
    allowed_set = set(allowed_rows)
    for name, orig_cpu in orig_v3_editable.items():
        if name == "text_emb.weight":
            cur = t3.text_emb.weight.detach().to("cpu", dtype=torch.float32)
        elif name == "text_head.weight":
            cur = t3.text_head.weight.detach().to("cpu", dtype=torch.float32)
        elif name == "text_head.bias":
            cur = t3.text_head.bias.detach().to("cpu", dtype=torch.float32)
        else:
            continue
        diff = (cur - orig_cpu).abs()
        mask = torch.ones(diff.size(0), dtype=torch.bool)
        for r in allowed_set:
            mask[r] = False
        max_non_target_diff[name] = float(diff[mask].max().item())

    ok = (len(changed_frozen) == 0) and all(v == 0.0 for v in max_non_target_diff.values())
    return {
        "frozen_ok": ok,
        "changed_frozen_params": changed_frozen,
        "max_abs_diff_non_target_rows": max_non_target_diff,
    }


def make_row_mask_hook(allowed_rows: list[int], param: torch.Tensor):
    mask_1d = torch.zeros(param.size(0), dtype=torch.bool, device=param.device)
    for r in allowed_rows:
        mask_1d[r] = True
    if param.ndim == 2:
        mask = mask_1d.unsqueeze(1)
    else:
        mask = mask_1d

    def hook(grad: torch.Tensor) -> torch.Tensor:
        return grad * mask.to(dtype=grad.dtype, device=grad.device)

    return hook


def build_safetensors_metadata(
    cand_name: str,
    epoch: int,
    metrics_dict: dict,
    n_train_etaling: int,
    n_val_etaling: int,
    etaling_tokens_seen: int,
    EA_tokens_seen: int,
    lex_data: dict,
    presets_data: dict,
) -> dict[str, str]:
    return {
        "model_name": "beng_t3_v3_1",
        "candidate_role": cand_name,
        "version": "3.1.0",
        "parent_model": "beng_t3_v3.safetensors",
        "surgery_mode": "frozen_backbone_etaling_rows_only",
        "etaling_tokens_in_dataset": str(etaling_tokens_seen),
        "uppercase_EA_tokens_in_dataset": str(EA_tokens_seen),
        "best_epoch": str(epoch),
        "surgery_metrics_json": json.dumps(metrics_dict, ensure_ascii=False),
        "train_etaling_clips": str(n_train_etaling),
        "val_etaling_clips": str(n_val_etaling),
        "lexicon_version": str(lex_data.get("_version", "3.0.0")),
        "recommended_preset": "narator_hidup_v31",
        "recommended_presets_json": json.dumps(presets_data.get("presets", {}), ensure_ascii=False),
        "training_date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def run_candidate(
    cand_name: str,
    init_mode: str,
    init_lr: float,
    min_lr: float,
    t3,
    hp,
    device,
    amp_dtype,
    batch_size: int,
    grad_accum: int,
    T3Cond,
    items: list[dict],
    etaling_train_idx: list[int],
    etaling_val_idx: list[int],
    non_etaling_val_idx: list[int],
    train_by_style: dict[str, list[int]],
    val_idx: list[int],
    val_by_style: dict[str, list[int]],
    det_val_pairs: dict[int, int],
    orig_v3_editable: dict[str, torch.Tensor],
    pretrained_rows: dict[str, dict[str, torch.Tensor]],
    frozen_digests: dict[str, str],
    editable_names: set[str],
    e_id: int,
    ea_id: int,
    E_id: int,
    EA_id: int,
    EA_token_count: int,
    total_etaling_tokens: int,
    lex_data: dict,
    presets_data: dict,
    non_etaling_vs_base: float,
) -> tuple[dict, dict]:
    print(f"\n=== CANDIDATE: {cand_name} (init={init_mode}, lr={init_lr}->{min_lr}) ===", flush=True)

    # Restore exact v3 baseline first
    restore_editable_from_cpu(t3, orig_v3_editable)
    text_head = getattr(t3, "text_head", None)

    if init_mode == "pretrained_etaling":
        with torch.no_grad():
            t3.text_emb.weight[ea_id].copy_(pretrained_rows["text_emb.weight"]["ea"].to(device=device, dtype=t3.text_emb.weight.dtype))
            t3.text_emb.weight[EA_id].copy_(pretrained_rows["text_emb.weight"]["EA"].to(device=device, dtype=t3.text_emb.weight.dtype))
            if text_head is not None and "text_head.weight" in pretrained_rows:
                text_head.weight[ea_id].copy_(pretrained_rows["text_head.weight"]["ea"].to(device=device, dtype=text_head.weight.dtype))
                text_head.weight[EA_id].copy_(pretrained_rows["text_head.weight"]["EA"].to(device=device, dtype=text_head.weight.dtype))
            if text_head is not None and "text_head.bias" in pretrained_rows and getattr(text_head, "bias", None) is not None:
                text_head.bias[ea_id].copy_(pretrained_rows["text_head.bias"]["ea"].to(device=device, dtype=text_head.bias.dtype))
                text_head.bias[EA_id].copy_(pretrained_rows["text_head.bias"]["EA"].to(device=device, dtype=text_head.bias.dtype))

    # Epoch 0 evaluation (right after init/swap)
    ev0_t, ev0_s, ev0_opt = evaluate_subset(
        t3, etaling_val_idx, items, val_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    init_dist = vec_metrics(t3.text_emb.weight[ea_id], orig_v3_editable["text_emb.weight"][e_id])
    print(
        f"  Ep  0 ({init_mode}): etaling_val_s={ev0_s:.5f} etaling_val_t={ev0_t:.5f} "
        f"L2(é,v3_e)={init_dist['l2_dist']:.6f} cos={init_dist['cos_sim']:.6f}",
        flush=True,
    )

    # Freeze EVERYTHING except text_emb.weight, text_head.weight, text_head.bias
    for p in t3.parameters():
        p.requires_grad = False
    trainable_params = []
    hooks = []
    allowed_rows = [ea_id, EA_id]

    t3.text_emb.weight.requires_grad = True
    trainable_params.append(t3.text_emb.weight)
    hooks.append(t3.text_emb.weight.register_hook(make_row_mask_hook(allowed_rows, t3.text_emb.weight)))

    if text_head is not None and hasattr(text_head, "weight") and text_head.weight is not None:
        text_head.weight.requires_grad = True
        trainable_params.append(text_head.weight)
        hooks.append(text_head.weight.register_hook(make_row_mask_hook(allowed_rows, text_head.weight)))
        if getattr(text_head, "bias", None) is not None:
            text_head.bias.requires_grad = True
            trainable_params.append(text_head.bias)
            hooks.append(text_head.bias.register_hook(make_row_mask_hook(allowed_rows, text_head.bias)))

    # CRITICAL: weight_decay=0.0 so non-é rows are never touched by AdamW decay!
    optimizer = torch.optim.AdamW(trainable_params, lr=init_lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps_per_epoch = max(1, math.ceil(len(etaling_train_idx) / batch_size / grad_accum))
    total_opt_steps = steps_per_epoch * MAX_EPOCHS
    warmup_steps = max(2, min(total_opt_steps // 10, 12))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return (min_lr / init_lr) + (1.0 - (min_lr / init_lr)) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = None if amp_dtype == torch.bfloat16 else torch.amp.GradScaler("cuda")

    best_vs = ev0_s
    best_vt = ev0_t
    best_ep = 0
    best_rows_cpu = snapshot_editable_cpu(t3)
    no_improve = 0
    ep_logs = []
    grad_assert_done = False

    train_rng = random.Random(SEED + (300 if init_mode == "v3" else 700))

    try:
        for epoch in range(1, MAX_EPOCHS + 1):
            t_ep = time.time()
            t3.train()
            order = etaling_train_idx[:]
            train_rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            tr_s, tr_t = [], []
            num_batches = math.ceil(len(order) / batch_size)

            for b_idx in range(num_batches):
                chunk = order[b_idx * batch_size : (b_idx + 1) * batch_size]
                batch = collate_cross_utterance(chunk, items, etaling_train_idx, train_by_style, hp, train_rng)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lt, ls, lopt = compute_batch_loss(t3, batch, device, T3Cond)

                if not torch.isfinite(lopt):
                    raise RuntimeError(f"{cand_name} non-finite loss ep={epoch} b={b_idx}: s={ls.item()} t={lt.item()}")

                tr_t.append(float(lt.item()))
                tr_s.append(float(ls.item()))

                scaled = lopt / grad_accum
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

                if not grad_assert_done:
                    g_emb = t3.text_emb.weight.grad
                    if g_emb is None:
                        print("GAGAL_REPLAN: text_emb.weight.grad is None!", flush=True)
                        raise RuntimeError("GRAD_NONE")
                    g_ea_norm = float(g_emb[ea_id].abs().sum().item())
                    g_e_norm = float(g_emb[e_id].abs().sum().item())
                    print(f"  GRAD_ASSERT ep1.b0: |grad[é={ea_id}]|={g_ea_norm:.6e}, |grad[e={e_id}]|={g_e_norm:.6e}", flush=True)
                    if g_ea_norm <= 0.0:
                        print("GAGAL_REPLAN: grad[é] is zero!", flush=True)
                        raise RuntimeError("GRAD_EA_ZERO")
                    if g_e_norm != 0.0:
                        print(f"GAGAL_REPLAN: grad[e] leaked ({g_e_norm})!", flush=True)
                        raise RuntimeError("GRAD_MASK_LEAK")
                    grad_assert_done = True

                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == num_batches:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            vt, vs, _ = evaluate_subset(
                t3, etaling_val_idx, items, val_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
            )
            cur_lr = float(optimizer.param_groups[0]["lr"])
            d_ea = vec_metrics(t3.text_emb.weight[ea_id], orig_v3_editable["text_emb.weight"][e_id])

            mark = ""
            if vs < best_vs - 1e-5:
                best_vs = vs
                best_vt = vt
                best_ep = epoch
                best_rows_cpu = snapshot_editable_cpu(t3)
                no_improve = 0
                mark = " [BEST]"
            else:
                no_improve += 1
                mark = f" (no_imp={no_improve}/{PATIENCE})"

            ep_rec = {
                "epoch": epoch,
                "train_loss_speech": round(float(np.mean(tr_s)), 5),
                "train_loss_text": round(float(np.mean(tr_t)), 5),
                "val_loss_speech_etaling": round(vs, 5),
                "val_loss_text_etaling": round(vt, 5),
                "l2_ea_vs_v3_e": d_ea["l2_dist"],
                "cos_ea_vs_v3_e": d_ea["cos_sim"],
                "lr": cur_lr,
                "sec": round(time.time() - t_ep, 2),
            }
            ep_logs.append(ep_rec)
            print(
                f"  Ep {epoch:2d}: tr_s={ep_rec['train_loss_speech']:.4f} val_s={vs:.5f} val_t={vt:.4f} "
                f"L2(é,e)={d_ea['l2_dist']:.5f} cos={d_ea['cos_sim']:.5f} lr={cur_lr:.2e} ({ep_rec['sec']}s){mark}",
                flush=True,
            )
            if no_improve >= PATIENCE:
                print(f"  Early stop {cand_name} at ep={epoch} (best_ep={best_ep}, best_val_s={best_vs:.5f}).", flush=True)
                break
    finally:
        for h in hooks:
            h.remove()

    # Restore best epoch rows
    restore_editable_from_cpu(t3, best_rows_cpu)

    # Uppercase É(370) delta transfer if few uppercase tokens in dataset
    ea_delta_transferred = False
    if EA_token_count < 10:
        with torch.no_grad():
            if init_mode == "v3":
                delta_emb = t3.text_emb.weight[ea_id] - orig_v3_editable["text_emb.weight"][e_id].to(device=device, dtype=t3.text_emb.weight.dtype)
                t3.text_emb.weight[EA_id].copy_(orig_v3_editable["text_emb.weight"][E_id].to(device=device, dtype=t3.text_emb.weight.dtype) + delta_emb)
                if text_head is not None and "text_head.weight" in orig_v3_editable:
                    dh = text_head.weight[ea_id] - orig_v3_editable["text_head.weight"][e_id].to(device=device, dtype=text_head.weight.dtype)
                    text_head.weight[EA_id].copy_(orig_v3_editable["text_head.weight"][E_id].to(device=device, dtype=text_head.weight.dtype) + dh)
                if text_head is not None and "text_head.bias" in orig_v3_editable and getattr(text_head, "bias", None) is not None:
                    db = text_head.bias[ea_id] - orig_v3_editable["text_head.bias"][e_id].to(device=device, dtype=text_head.bias.dtype)
                    text_head.bias[EA_id].copy_(orig_v3_editable["text_head.bias"][E_id].to(device=device, dtype=text_head.bias.dtype) + db)
            else:
                delta_emb = t3.text_emb.weight[ea_id] - pretrained_rows["text_emb.weight"]["ea"].to(device=device, dtype=t3.text_emb.weight.dtype)
                t3.text_emb.weight[EA_id].copy_(pretrained_rows["text_emb.weight"]["EA"].to(device=device, dtype=t3.text_emb.weight.dtype) + delta_emb)
                if text_head is not None and "text_head.weight" in pretrained_rows:
                    dh = text_head.weight[ea_id] - pretrained_rows["text_head.weight"]["ea"].to(device=device, dtype=text_head.weight.dtype)
                    text_head.weight[EA_id].copy_(pretrained_rows["text_head.weight"]["EA"].to(device=device, dtype=text_head.weight.dtype) + dh)
                if text_head is not None and "text_head.bias" in pretrained_rows and getattr(text_head, "bias", None) is not None:
                    db = text_head.bias[ea_id] - pretrained_rows["text_head.bias"]["ea"].to(device=device, dtype=text_head.bias.dtype)
                    text_head.bias[EA_id].copy_(pretrained_rows["text_head.bias"]["EA"].to(device=device, dtype=text_head.bias.dtype) + db)
        ea_delta_transferred = True
        print(f"  DELTA_TRANSFER_UPPERCASE_É: applied (EA_token_count={EA_token_count} < 10)", flush=True)

    # Strict frozen-backbone verification
    frozen_check = verify_frozen_invariant(t3, orig_v3_editable, frozen_digests, editable_names, allowed_rows)
    _, non_et_vs_after, _ = evaluate_subset(
        t3, non_etaling_val_idx, items, val_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    non_et_delta = abs(non_et_vs_after - non_etaling_vs_base)

    final_dist_ea_vs_e = vec_metrics(t3.text_emb.weight[ea_id], orig_v3_editable["text_emb.weight"][e_id])
    final_dist_EA_vs_E = vec_metrics(t3.text_emb.weight[EA_id], orig_v3_editable["text_emb.weight"][E_id])
    final_dist_ea_vs_pretrained = vec_metrics(t3.text_emb.weight[ea_id], pretrained_rows["text_emb.weight"]["ea"])

    metrics_summary = {
        "name": cand_name,
        "init_mode": init_mode,
        "init_lr": init_lr,
        "min_lr": min_lr,
        "best_epoch": best_ep,
        "ep0_val_speech_etaling": round(ev0_s, 5),
        "best_val_speech_etaling": round(best_vs, 5),
        "delta_val_speech_etaling_vs_ep0": round(best_vs - ev0_s, 5),
        "best_val_text_etaling": round(best_vt, 5),
        "non_etaling_val_speech_base": round(non_etaling_vs_base, 6),
        "non_etaling_val_speech_after": round(non_et_vs_after, 6),
        "non_etaling_val_speech_abs_delta": round(non_et_delta, 7),
        "ea_vs_v3_e": final_dist_ea_vs_e,
        "EA_vs_v3_E": final_dist_EA_vs_E,
        "ea_vs_pretrained_ea": final_dist_ea_vs_pretrained,
        "ea_delta_transferred_to_EA": ea_delta_transferred,
        "frozen_check": frozen_check,
    }
    print(
        f"  VERIFY {cand_name}: frozen_ok={frozen_check['frozen_ok']} non_et_delta={non_et_delta:.7f} "
        f"L2(é,v3_e)={final_dist_ea_vs_e['l2_dist']:.5f} cos={final_dist_ea_vs_e['cos_sim']:.5f} "
        f"best_ep={best_ep} val_s={best_vs:.5f}",
        flush=True,
    )

    out_ckpt = CKPT_DIR / f"{cand_name}.safetensors"
    cpu_state = {k: v.detach().to("cpu", dtype=torch.float16).contiguous() for k, v in t3.state_dict().items()}
    meta = build_safetensors_metadata(
        cand_name,
        best_ep,
        metrics_summary,
        len(etaling_train_idx),
        len(etaling_val_idx),
        total_etaling_tokens,
        EA_token_count,
        lex_data,
        presets_data,
    )
    save_file(cpu_state, str(out_ckpt), metadata=meta)
    sz = out_ckpt.stat().st_size
    print(f"  SAVED {out_ckpt.name}: {sz} bytes ({sz/1e6:.1f} MB)", flush=True)

    cand_entry = {
        "role": cand_name,
        "path": str(out_ckpt),
        "bytes": sz,
        **metrics_summary,
    }
    return cand_entry, {"summary": metrics_summary, "epochs": ep_logs}


def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    rows = [json.loads(line) for line in META_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    lex_data = json.loads(LEXICON_PATH.read_text(encoding="utf-8")) if LEXICON_PATH.exists() else {}
    presets_data = json.loads(PRESETS_PATH.read_text(encoding="utf-8")) if PRESETS_PATH.exists() else {}
    print(f"=== TRAIN T3 V3.1 (FROZEN-BACKBONE é/É TOKEN SURGERY): {len(rows)} CLIPS ===", flush=True)

    from chatterbox.tts import ChatterboxTTS, punc_norm
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    device = torch.device("cuda")
    model = ChatterboxTTS.from_pretrained(device="cuda")
    t3 = model.t3
    hp = t3.hp

    tok_inner = model.tokenizer.tokenizer
    e_id = tok_inner.token_to_id("e")
    ea_id = tok_inner.token_to_id("é")
    E_id = tok_inner.token_to_id("E")
    EA_id = tok_inner.token_to_id("É")
    if None in (e_id, ea_id, E_id, EA_id):
        raise RuntimeError(f"Tokenizer missing e/é tokens: e={e_id} é={ea_id} E={E_id} É={EA_id}")

    # CRITICAL: Snapshot pretrained é/É rows BEFORE loading v3 checkpoint!
    pretrained_rows = {
        "text_emb.weight": {
            "ea": t3.text_emb.weight[ea_id].detach().float().cpu().clone(),
            "EA": t3.text_emb.weight[EA_id].detach().float().cpu().clone(),
        }
    }
    text_head = getattr(t3, "text_head", None)
    if text_head is not None and hasattr(text_head, "weight") and text_head.weight is not None:
        pretrained_rows["text_head.weight"] = {
            "ea": text_head.weight[ea_id].detach().float().cpu().clone(),
            "EA": text_head.weight[EA_id].detach().float().cpu().clone(),
        }
        if getattr(text_head, "bias", None) is not None:
            pretrained_rows["text_head.bias"] = {
                "ea": text_head.bias[ea_id].detach().float().cpu().clone(),
                "EA": text_head.bias[EA_id].detach().float().cpu().clone(),
            }
    print(f"PRETRAINED_ETALING_SNAPSHOT_OK: e={e_id}, é={ea_id}, E={E_id}, É={EA_id}", flush=True)

    # Load v3 checkpoint
    if not DRIVE_V3_CKPT.exists():
        raise FileNotFoundError(f"Parent model missing: {DRIVE_V3_CKPT}")
    state = load_file(str(DRIVE_V3_CKPT), device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    t3.load_state_dict(state, strict=False)
    t3.float()

    orig_v3_editable = snapshot_editable_cpu(t3)
    editable_names = set(orig_v3_editable.keys())
    frozen_digests = snapshot_frozen_digests(t3, editable_names)

    init_v3_ea_vs_e = vec_metrics(orig_v3_editable["text_emb.weight"][ea_id], orig_v3_editable["text_emb.weight"][e_id])
    init_pre_ea_vs_e = vec_metrics(pretrained_rows["text_emb.weight"]["ea"], orig_v3_editable["text_emb.weight"][e_id])
    print(f"INITIAL_DIST v3(é,e): {init_v3_ea_vs_e}", flush=True)
    print(f"INITIAL_DIST pretrained(é,v3_e): {init_pre_ea_vs_e}", flush=True)

    # Pre-tokenize dataset_v3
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
            n_ea = int((raw_t == ea_id).sum().item())
            n_EA = int((raw_t == EA_id).sum().item())
            ea_token_count += n_ea
            EA_token_count += n_EA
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
                "has_etaling": bool((n_ea + n_EA) > 0),
                "text_tokens": t_tok,
                "speech_tokens": s_tok,
                "speaker_emb": spk_emb,
                "cond_prompt": cond_prompt,
                "emotion_val": EMOTION_MAP.get(r["style"], 0.50),
            })

    total_etaling_tokens = ea_token_count + EA_token_count
    print(f"Tokenized {len(items)} clips. TOKENS: é({ea_id})={ea_token_count}, É({EA_id})={EA_token_count}, total={total_etaling_tokens}", flush=True)

    model.ve.to("cpu")
    model.s3gen.to("cpu")
    torch.cuda.empty_cache()

    # Identical stratified split as v3 (seed=42, (style, has_etaling))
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

    etaling_train_idx = [i for i in train_idx if items[i]["has_etaling"]]
    etaling_val_idx = [i for i in val_idx if items[i]["has_etaling"]]
    non_etaling_val_idx = [i for i in val_idx if not items[i]["has_etaling"]]

    train_by_style: dict[str, list[int]] = {}
    for idx in etaling_train_idx:
        train_by_style.setdefault(items[idx]["style"], []).append(idx)
    val_by_style: dict[str, list[int]] = {}
    for idx in val_idx:
        val_by_style.setdefault(items[idx]["style"], []).append(idx)

    det_val_pairs = {}
    for idx in val_idx:
        same = [k for k in val_by_style.get(items[idx]["style"], []) if k != idx]
        other = [k for k in val_idx if k != idx]
        det_val_pairs[idx] = same[0] if same else (other[0] if other else idx)

    print(
        f"SPLIT: etaling_train={len(etaling_train_idx)}, etaling_val={len(etaling_val_idx)}, "
        f"non_etaling_val={len(non_etaling_val_idx)}",
        flush=True,
    )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    batch_size = 4 if vram_gb >= 20.0 else 2
    grad_accum = 2 if batch_size == 4 else 4

    print(f"GPU={gpu_name} ({vram_gb:.1f}GB) prec={'bf16' if use_bf16 else 'fp16'} bs={batch_size}x{grad_accum}", flush=True)

    # Baseline v3 eval
    base_et_t, base_et_s, _ = evaluate_subset(
        t3, etaling_val_idx, items, val_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    base_non_t, base_non_s, _ = evaluate_subset(
        t3, non_etaling_val_idx, items, val_idx, val_by_style, det_val_pairs, batch_size, hp, device, amp_dtype, T3Cond
    )
    print(
        f"BASELINE_V3: etaling_val_s={base_et_s:.5f} etaling_val_t={base_et_t:.5f} | "
        f"non_etaling_val_s={base_non_s:.6f} non_etaling_val_t={base_non_t:.5f}",
        flush=True,
    )

    cand_entries = []
    cand_histories = {}

    for cand_name, init_mode, init_lr, min_lr in [
        ("candA_from_v3", "v3", 2.5e-3, 2.0e-4),
        ("candB_from_pretrained_etaling", "pretrained_etaling", 2.0e-3, 1.5e-4),
    ]:
        entry, hist = run_candidate(
            cand_name,
            init_mode,
            init_lr,
            min_lr,
            t3,
            hp,
            device,
            amp_dtype,
            batch_size,
            grad_accum,
            T3Cond,
            items,
            etaling_train_idx,
            etaling_val_idx,
            non_etaling_val_idx,
            train_by_style,
            val_idx,
            val_by_style,
            det_val_pairs,
            orig_v3_editable,
            pretrained_rows,
            frozen_digests,
            editable_names,
            e_id,
            ea_id,
            E_id,
            EA_id,
            EA_token_count,
            total_etaling_tokens,
            lex_data,
            presets_data,
            base_non_s,
        )
        cand_entries.append(entry)
        cand_histories[cand_name] = hist

    cand_meta = {
        "version": "v3.1",
        "parent_model": str(DRIVE_V3_CKPT),
        "baseline_v3": {
            "etaling_val_loss_speech": round(base_et_s, 5),
            "etaling_val_loss_text": round(base_et_t, 5),
            "non_etaling_val_loss_speech": round(base_non_s, 6),
            "non_etaling_val_loss_text": round(base_non_t, 5),
            "v3_ea_vs_e": init_v3_ea_vs_e,
            "pretrained_ea_vs_v3_e": init_pre_ea_vs_e,
        },
        "tokens": {
            "e_id": e_id,
            "ea_id": ea_id,
            "E_id": E_id,
            "EA_id": EA_id,
            "ea_token_count": ea_token_count,
            "EA_token_count": EA_token_count,
            "etaling_train_clips": len(etaling_train_idx),
            "etaling_val_clips": len(etaling_val_idx),
            "non_etaling_val_clips": len(non_etaling_val_idx),
        },
        "candidates": cand_entries,
    }
    (CKPT_DIR / "cand_meta_v31.json").write_text(json.dumps(cand_meta, indent=2), encoding="utf-8")

    history = {
        **cand_meta,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "precision": "bf16" if use_bf16 else "fp16",
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "candidate_logs": cand_histories,
        "total_train_sec": round(time.time() - t0, 2),
    }
    hist_path = OUT_DIR / "training_history_v3_1.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil.copy2(hist_path, DRIVE_MODELS_DIR / "training_history_v3_1.json")

    all_frozen_ok = all(c["frozen_check"]["frozen_ok"] for c in cand_entries)
    print(
        f"SURGERY_V31_DONE: all_frozen_ok={all_frozen_ok} elapsed={history['total_train_sec']}s",
        flush=True,
    )
    if not all_frozen_ok:
        print("GAGAL_REPLAN: Frozen-backbone invariant violated!", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
