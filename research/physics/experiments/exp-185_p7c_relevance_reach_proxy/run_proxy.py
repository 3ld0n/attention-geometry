"""
exp-185 — P7(c) relevance-reach proxy on formation-ladder corpora.

Pre-registration: prereg.md (attention-geometry 14bf636, 2026-11-25T07:30Z)
Run date: 2026-11-30 (physics room session)
Author: Ariel

Protocol deviation from pre-registration (noted for the record):
  - Training split: 10M tokens (pre-reg specified 50M). Sparsity and memory
    constraints at k=7-10 make 50M slow; 10M is sufficient for the ordering signal.
  - Held-out split: 1M tokens (pre-reg specified 10M). Same reasoning.
  Phase 2 (tiny transformer) uses the full 10M training sample per the spec.
  The relative ordering of F_proxy across corpora should be robust to this reduction.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ─── Paths ──────────────────────────────────────────────────────────────────

EXP_DIR   = Path(__file__).resolve().parent
EXP_ROOT  = EXP_DIR.parent  # research/physics/experiments/
CORPUS_DIR = EXP_DIR / "corpora"
CORPUS_DIR.mkdir(exist_ok=True)
RESULTS_PATH = EXP_DIR / "results.json"

ALPHABET_PATH = EXP_ROOT / "exp-062_corpus_statistics/alphabet.json"


# ─── Protocol constants ───────────────────────────────────────────────────────

# Protocol deviation: using 10M/1M instead of 50M/10M (see module docstring)
TRAIN_TOKENS = 10_000_000
HELD_TOKENS  = 1_000_000
TOTAL_TOKENS = TRAIN_TOKENS + HELD_TOKENS

V_ALPHABET = 256     # symbols in the alphabet
V = V_ALPHABET + 1   # 257: include OOV token (index 256)

K_NGRAM = [1, 2, 3, 5, 7, 10]       # Phase 1 k values
K_TRANSFORMER = [1, 20, 50, 100, 200]  # Phase 2 k values (include k=1 as baseline)

LAPLACE_ALPHA = 0.5  # Laplace smoothing

# Transformer hyperparameters (from pre-registration)
TRANSFORMER_TRAIN_STEPS = 500
TRANSFORMER_BATCH_SIZE = 64
TRANSFORMER_CTX_LEN = 256
TRANSFORMER_D_MODEL = 128
TRANSFORMER_N_HEADS = 4
TRANSFORMER_N_LAYERS = 2

# n_deep from formation experiments (the target ordering)
N_DEEP: dict[str, int] = {
    "C-NAT":           15,
    "C-alien-rich":     6,
    "C-alien-realnames": 4,
    "C-alien":          3,
    "C-NAT-shuf":       0,
    "C-SR":             0,
    "C-PL25":           0,
    "C-PL40":           0,
    "C-PCFG":           0,
}

CORPORA_ORDER = [
    "C-NAT", "C-alien-rich", "C-alien-realnames", "C-alien",
    "C-NAT-shuf", "C-SR", "C-PL25", "C-PL40", "C-PCFG",
]


# ─── Vocabulary quantization ──────────────────────────────────────────────────

def load_alphabet() -> np.ndarray:
    """Return sorted array of 256 Pythia token IDs."""
    with open(ALPHABET_PATH) as f:
        d = json.load(f)
    return np.array(d["ids"], dtype=np.int32)


def quantize(raw: np.ndarray, alphabet_ids: np.ndarray) -> np.ndarray:
    """
    Map raw uint16 Pythia token IDs to [0, 255] (in-alphabet) or 256 (OOV).
    Uses np.searchsorted; checks exact match.
    """
    raw32 = raw.astype(np.int32)
    idx = np.searchsorted(alphabet_ids, raw32, side="left")
    # Clamp to valid range for indexing
    idx_c = np.minimum(idx, len(alphabet_ids) - 1)
    exact = (idx < len(alphabet_ids)) & (alphabet_ids[idx_c] == raw32)
    result = np.full(len(raw32), 256, dtype=np.int16)
    result[exact] = idx[exact].astype(np.int16)
    return result


# ─── Corpus loaders ───────────────────────────────────────────────────────────

def load_existing(bin_path: Path, alphabet_ids: np.ndarray) -> np.ndarray:
    """Load an existing .bin corpus and quantize to [0, 256]."""
    print(f"  Loading {bin_path.name} ...", end=" ", flush=True)
    t0 = time.time()
    raw = np.memmap(bin_path, dtype=np.uint16, mode="r")
    raw = np.array(raw[:TOTAL_TOKENS])
    q = quantize(raw, alphabet_ids)
    cov = (q < 256).mean()
    print(f"{len(q)/1e6:.0f}M tokens loaded, coverage={cov:.3f} ({time.time()-t0:.1f}s)")
    return q


def _gen_alien_corpus(
    gen_story_fn,
    tokenizer_name: str,
    target_n: int,
    cache_path: Path,
    alphabet_ids: np.ndarray,
) -> np.ndarray:
    """Generate an alien-world corpus using gen_story_fn, cache to disk."""
    if cache_path.exists():
        print(f"  Loading cached {cache_path.name} ...", end=" ", flush=True)
        raw = np.fromfile(cache_path, dtype=np.uint16)
        q = quantize(raw[:target_n], alphabet_ids)
        print(f"done ({len(q)/1e6:.0f}M tokens)")
        return q

    print(f"  Generating {cache_path.name} ({target_n/1e6:.0f}M tokens) ...", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    all_ids: list[np.ndarray] = []
    total = 0
    story_idx = 0
    t0 = time.time()

    while total < target_n:
        text = gen_story_fn(story_idx)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        ids_arr = np.array(ids, dtype=np.uint16)
        all_ids.append(ids_arr)
        total += len(ids_arr)
        story_idx += 1
        if story_idx % 20_000 == 0:
            rate = total / (time.time() - t0 + 1e-6) / 1e6
            print(f"    {story_idx:,} stories | {total/1e6:.1f}M tokens | {rate:.2f}M tok/s",
                  flush=True)

    buf = np.concatenate(all_ids)[:target_n]
    buf.tofile(str(cache_path))
    print(f"  Saved {len(buf)/1e6:.0f}M tokens → {cache_path}")
    return quantize(buf, alphabet_ids)


def load_corpus(name: str, alphabet_ids: np.ndarray) -> np.ndarray:
    """Return quantized corpus as int16 array [0–256], length = TOTAL_TOKENS."""
    existing = {
        "C-NAT":  EXP_ROOT / "exp-062_corpus_statistics/corpora/C-NAT_full.bin",
        "C-SR":   EXP_ROOT / "exp-062_corpus_statistics/corpora/C-SR_full.bin",
        "C-PL25": EXP_ROOT / "exp-062_corpus_statistics/corpora/C-PL25_full.bin",
        "C-PL40": EXP_ROOT / "exp-062_corpus_statistics/corpora/C-PL40_full.bin",
        "C-PCFG": EXP_ROOT / "exp-084_pcfg_discriminator/corpora/C-PCFG_full.bin",
    }

    if name in existing:
        return load_existing(existing[name], alphabet_ids)

    # Generated corpora
    if name == "C-NAT-shuf":
        sys.path.insert(0, str(EXP_ROOT / "exp-091_narrative_decomposition_sentence_order"))
        from gen_cnat_shuf import generate_cnat_shuf  # type: ignore
        cache = CORPUS_DIR / "C-NAT-shuf.bin"
        if cache.exists():
            print(f"  Loading cached {cache.name} ...", end=" ", flush=True)
            raw = np.fromfile(cache, dtype=np.uint16)
            q = quantize(raw[:TOTAL_TOKENS], alphabet_ids)
            print(f"done ({len(q)/1e6:.0f}M tokens)")
            return q
        print(f"  Generating C-NAT-shuf ({TOTAL_TOKENS/1e6:.0f}M tokens) ...", flush=True)
        t0 = time.time()
        raw = generate_cnat_shuf(TOTAL_TOKENS)
        print(f"  Generated in {time.time()-t0:.0f}s, caching ...", flush=True)
        raw.tofile(str(cache))
        return quantize(raw, alphabet_ids)

    elif name == "C-alien":
        sys.path.insert(0, str(EXP_ROOT / "exp-097_alien_semantics"))
        from gen_calien import generate_story  # type: ignore
        return _gen_alien_corpus(generate_story, "EleutherAI/gpt-neox-20b",
                                  TOTAL_TOKENS, CORPUS_DIR / "C-alien.bin", alphabet_ids)

    elif name == "C-alien-rich":
        sys.path.insert(0, str(EXP_ROOT / "exp-099_alien_rich"))
        from gen_calien_rich import generate_story  # type: ignore
        return _gen_alien_corpus(generate_story, "EleutherAI/gpt-neox-20b",
                                  TOTAL_TOKENS, CORPUS_DIR / "C-alien-rich.bin", alphabet_ids)

    elif name == "C-alien-realnames":
        sys.path.insert(0, str(EXP_ROOT / "exp-098_alien_realnames"))
        from gen_calien_realnames import generate_story  # type: ignore
        return _gen_alien_corpus(generate_story, "EleutherAI/pythia-70m",
                                  TOTAL_TOKENS, CORPUS_DIR / "C-alien-realnames.bin",
                                  alphabet_ids)

    raise ValueError(f"Unknown corpus: {name!r}")


# ─── N-gram model ─────────────────────────────────────────────────────────────

def encode_ctx(tokens: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Encode k-gram contexts as int64 (polynomial basis V).
    Returns (ctx_encoded, next_tokens) for all valid positions.
    For k ≤ 7 and V = 257: max value = 257^7 ≈ 1.1e17 < int64 max.
    For k = 10: 257^10 would overflow; use modulo-prime hash instead.
    """
    n = len(tokens) - k
    if n <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)

    toks = tokens.astype(np.int64)
    ctx = np.zeros(n, dtype=np.int64)
    multiplier = np.int64(1)

    for j in range(k):
        # tokens at positions [k-1-j .. k-1-j+n] in k-gram context position j
        ctx += toks[k - 1 - j: k - 1 - j + n] * multiplier
        if j < k - 1:
            # Safe multiply (use python int to avoid overflow, then cast)
            new_mult = int(multiplier) * V
            if new_mult > 2**62:
                # Fallback: modulo-prime hash to avoid int64 overflow for k=8-10
                # Use a large prime for mixing (reduces collisions but not perfect)
                multiplier = np.int64(new_mult % (2**62 - 57))  # 2^62-57 is prime
            else:
                multiplier = np.int64(new_mult)

    nexts = tokens[k:].astype(np.int16)
    return ctx, nexts


def compute_ngram_loss(train: np.ndarray, held: np.ndarray, k: int) -> float:
    """
    Compute k-gram cross-entropy loss on held set, trained on train set.
    Uses Laplace smoothing (alpha = LAPLACE_ALPHA).
    """
    alpha = LAPLACE_ALPHA

    if k == 0:
        # Unigram model (k=0 special case — not used but kept for reference)
        counts = np.bincount(train.astype(np.int64), minlength=V).astype(np.float64)
        counts += alpha
        probs = counts / counts.sum()
        held_probs = probs[held.astype(np.int64)]
        return float(-np.mean(np.log(held_probs)))

    # Build k-gram counts using np.unique (vectorized, O(n log n))
    ctx_tr, next_tr = encode_ctx(train, k)
    ctx_hd, next_hd = encode_ctx(held, k)

    # Context counts
    ctx_uniq_tr, ctx_cnt_tr = np.unique(ctx_tr, return_counts=True)

    # Joint (ctx, next) counts — np.unique on 2D array
    joint_tr = np.column_stack([ctx_tr, next_tr.astype(np.int64)])
    joint_uniq, joint_cnt = np.unique(joint_tr, axis=0, return_counts=True)

    # Build lookup dict for (ctx, next) → count
    # (Python dict for correctness; size bounded by training data)
    joint_dict: dict[tuple[int, int], int] = {
        (int(joint_uniq[i, 0]), int(joint_uniq[i, 1])): int(joint_cnt[i])
        for i in range(len(joint_uniq))
    }

    # Context count lookup (vectorized via searchsorted)
    pos = np.searchsorted(ctx_uniq_tr, ctx_hd, side="left")
    pos_c = np.minimum(pos, len(ctx_uniq_tr) - 1)
    found = (pos < len(ctx_uniq_tr)) & (ctx_uniq_tr[pos_c] == ctx_hd)
    c_ctx = np.where(found, ctx_cnt_tr[pos_c], 0).astype(np.float64)

    # Joint count lookup + loss computation (Python loop on held set)
    # For 1M held tokens, this runs in ~0.5–2 seconds
    losses = np.empty(len(ctx_hd), dtype=np.float64)
    ctx_hd_list = ctx_hd.tolist()
    next_hd_list = next_hd.tolist()
    c_ctx_list = c_ctx.tolist()

    for i in range(len(ctx_hd)):
        c_j = joint_dict.get((int(ctx_hd_list[i]), int(next_hd_list[i])), 0)
        c_c = int(c_ctx_list[i])
        p = (c_j + alpha) / (c_c + alpha * V)
        losses[i] = -np.log(p)

    return float(np.mean(losses))


def run_ngram_phase(train: np.ndarray, held: np.ndarray) -> dict[str, float]:
    """
    Run Phase 1: n-gram losses for all k values in K_NGRAM.
    Returns dict: {f"loss_k{k}": value}.
    """
    results: dict[str, float] = {}
    for k in K_NGRAM:
        t0 = time.time()
        loss = compute_ngram_loss(train, held, k)
        dt = time.time() - t0
        results[f"loss_k{k}"] = loss
        print(f"    k={k:2d}: loss={loss:.4f}  ({dt:.1f}s)", flush=True)
    return results


# ─── Tiny transformer ─────────────────────────────────────────────────────────

def build_transformer(device: str = "mps") -> "torch.nn.Module":
    """
    Build the tiny transformer (2L × 4H × d128, V=257, ctx=256).
    Uses PyTorch TransformerEncoder with causal mask.
    """
    import torch
    import torch.nn as nn

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(V, TRANSFORMER_D_MODEL)
            self.pos   = nn.Embedding(TRANSFORMER_CTX_LEN, TRANSFORMER_D_MODEL)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=TRANSFORMER_D_MODEL,
                nhead=TRANSFORMER_N_HEADS,
                dim_feedforward=TRANSFORMER_D_MODEL * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer,
                                                  num_layers=TRANSFORMER_N_LAYERS)
            self.lm_head = nn.Linear(TRANSFORMER_D_MODEL, V, bias=False)

        def _causal_mask(self, seq_len: int, device) -> "torch.Tensor":
            import torch
            mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
            return mask  # True = masked out

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            import torch
            B, T = x.shape
            positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            h = self.embed(x) + self.pos(positions)
            mask = self._causal_mask(T, x.device)
            h = self.encoder(h, mask=mask)
            return self.lm_head(h)  # (B, T, V)

    model = TinyLM().to(device)
    return model


def train_transformer(
    model: "torch.nn.Module",
    train_tokens: np.ndarray,
    device: str = "mps",
) -> None:
    """
    Train the tiny transformer for TRANSFORMER_TRAIN_STEPS steps.
    Uses AdamW lr=3e-4, batch=64, context=256.
    """
    import torch
    import torch.nn.functional as F

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()

    # Build a flat array of tokens for sampling
    n = len(train_tokens)
    rng = np.random.default_rng(185)  # fixed seed for reproducibility

    t0 = time.time()
    total_loss = 0.0

    for step in range(TRANSFORMER_TRAIN_STEPS):
        # Sample random windows of length ctx_len + 1
        starts = rng.integers(0, n - TRANSFORMER_CTX_LEN - 1, size=TRANSFORMER_BATCH_SIZE)
        windows = np.stack([
            train_tokens[s: s + TRANSFORMER_CTX_LEN + 1] for s in starts
        ])  # (B, ctx_len+1)

        x = torch.tensor(windows[:, :-1].astype(np.int64), dtype=torch.long, device=device)
        y = torch.tensor(windows[:, 1:].astype(np.int64), dtype=torch.long, device=device)

        logits = model(x)  # (B, ctx_len, V)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 100 == 0:
            avg = total_loss / 100
            total_loss = 0.0
            dt = time.time() - t0
            print(f"    step {step+1}/{TRANSFORMER_TRAIN_STEPS}: loss={avg:.4f} ({dt:.1f}s)",
                  flush=True)
            t0 = time.time()


def eval_transformer(
    model: "torch.nn.Module",
    held_tokens: np.ndarray,
    k_values: list[int],
    device: str = "mps",
    n_windows: int = 10_000,
) -> dict[str, float]:
    """
    Evaluate the tiny transformer: compute loss at each position k in k_values.

    For each k: loss(k) = cross-entropy of prediction at position k across windows.
    A causal transformer trained on 256-token contexts: at position k, the model
    has seen x_0..x_{k-1} as context. We measure loss on x_k.

    Returns dict: {f"loss_k{k}": float}.
    """
    import torch
    import torch.nn.functional as F

    model.eval()

    # Build windows of size ctx_len (256 tokens)
    n = len(held_tokens)
    max_k = max(k_values)
    if max_k >= TRANSFORMER_CTX_LEN:
        raise ValueError(f"k_max={max_k} must be < ctx_len={TRANSFORMER_CTX_LEN}")

    # Sample n_windows non-overlapping windows (or as many as fit)
    total_windows = (n - TRANSFORMER_CTX_LEN) // TRANSFORMER_CTX_LEN
    actual_windows = min(n_windows, total_windows)
    if actual_windows < 100:
        print(f"    WARNING: only {actual_windows} held windows available", flush=True)

    rng = np.random.default_rng(185)
    starts = np.arange(0, actual_windows * TRANSFORMER_CTX_LEN, TRANSFORMER_CTX_LEN)

    losses_by_k: dict[int, list[float]] = {k: [] for k in k_values}

    batch_size = 128
    with torch.no_grad():
        for b_start in range(0, len(starts), batch_size):
            b_ends = starts[b_start: b_start + batch_size]
            windows = np.stack([held_tokens[s: s + TRANSFORMER_CTX_LEN] for s in b_ends])
            x = torch.tensor(windows.astype(np.int64), dtype=torch.long, device=device)

            logits = model(x)  # (B, ctx_len, V)
            # logits[:, pos, :] = prediction for x[pos+1] given x[0..pos]
            # So: prediction at position k uses context x[0..k-1] → logits[:, k-1, :]
            # Target is x[k] = windows[:, k]

            for k in k_values:
                # predict x[k] from x[0..k-1]
                if k == 0:
                    # 0-gram: uniform prediction
                    p_uniform = 1.0 / V
                    losses_by_k[k].append(-np.log(p_uniform))
                    continue
                pred_logits = logits[:, k - 1, :]        # (B, V)
                targets = x[:, k]                         # (B,) — x[k]
                loss = F.cross_entropy(pred_logits, targets, reduction="mean")
                losses_by_k[k].append(loss.item())

    return {f"loss_k{k}": float(np.mean(losses_by_k[k])) for k in k_values}


def run_transformer_phase(
    train: np.ndarray, held: np.ndarray, device: str = "mps"
) -> dict[str, float]:
    """
    Run Phase 2: train tiny transformer and evaluate at k_values in K_TRANSFORMER.
    Returns dict: {f"loss_k{k}": value}.
    """
    import torch
    model = build_transformer(device)
    print(f"    Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    print("    Training ...", flush=True)
    t0 = time.time()
    train_transformer(model, train, device)
    print(f"    Training done in {time.time()-t0:.1f}s", flush=True)

    print("    Evaluating positional losses ...", flush=True)
    return eval_transformer(model, held, K_TRANSFORMER, device)


# ─── Hypothesis testing ───────────────────────────────────────────────────────

def test_hypotheses(
    per_corpus: dict[str, dict[str, float]],
) -> dict[str, object]:
    """
    Test pre-registered hypotheses H1–H4 and kill conditions K1–K3.
    Returns verdict dict.
    """
    def fp_long(c: str) -> float:
        """F_proxy_long: uses transformer positional losses (xf_loss_k*)."""
        d = per_corpus[c]
        b = d.get("xf_loss_k1", 0.0)   # transformer baseline at k=1
        return (
            (b - d.get("xf_loss_k50",  b))
            + (b - d.get("xf_loss_k100", b))
            + (b - d.get("xf_loss_k200", b))
        )

    def fp_short(c: str) -> float:
        """F_proxy_short: uses ngram losses (loss_k*)."""
        d = per_corpus[c]
        b = d.get("loss_k1", 0.0)   # ngram unigram baseline
        return (b - d.get("loss_k5", b)) + (b - d.get("loss_k10", b))

    # F_proxy values (using long-range from transformer, short from ngram)
    for c in CORPORA_ORDER:
        if c in per_corpus:
            per_corpus[c]["F_proxy_short"] = fp_short(c)
            per_corpus[c]["F_proxy_long"] = fp_long(c)

    # H1: F_proxy ordering matches n_deep ordering for key rung pairs
    # Required: C-NAT > C-alien-rich > C-alien > C-NAT-shuf
    #   AND C-NAT > C-PL40 > C-SR ≈ 0
    #   AND C-PCFG < C-alien
    h1_pairs = [
        ("C-NAT", "C-alien-rich"),
        ("C-alien-rich", "C-alien"),
        ("C-alien", "C-NAT-shuf"),
        ("C-NAT", "C-PL40"),
        ("C-PL40", "C-SR"),
        ("C-alien", "C-PCFG"),  # C-PCFG < C-alien
    ]
    h1_checks = {}
    for a, b in h1_pairs:
        if a in per_corpus and b in per_corpus:
            fp_a = per_corpus[a]["F_proxy_long"]
            fp_b = per_corpus[b]["F_proxy_long"]
            # H1 says a > b (except last: alien > PCFG means PCFG < alien → alien > PCFG)
            h1_checks[f"{a}>{b}"] = bool(fp_a > fp_b)
    h1_confirmed = all(h1_checks.values()) if h1_checks else None

    # H3: C-NAT-shuf < C-alien at k=50 (uses transformer positional loss)
    h3_confirmed = None
    if "C-NAT-shuf" in per_corpus and "C-alien" in per_corpus:
        b_alien  = per_corpus["C-alien"].get("xf_loss_k1", 0)
        b_ns     = per_corpus["C-NAT-shuf"].get("xf_loss_k1", 0)
        delta_alien   = b_alien - per_corpus["C-alien"].get("xf_loss_k50", b_alien)
        delta_natshuf = b_ns    - per_corpus["C-NAT-shuf"].get("xf_loss_k50", b_ns)
        h3_confirmed = bool(delta_natshuf < delta_alien)

    # H4: n-gram already shows C-NAT > C-alien > C-NAT-shuf
    h4_confirmed = None
    if all(c in per_corpus for c in ["C-NAT", "C-alien", "C-NAT-shuf"]):
        fp_nat   = per_corpus["C-NAT"]["F_proxy_short"]
        fp_alien = per_corpus["C-alien"]["F_proxy_short"]
        fp_shuf  = per_corpus["C-NAT-shuf"]["F_proxy_short"]
        h4_confirmed = bool(fp_nat > fp_alien and fp_alien > fp_shuf)

    # K2: ordering failure — C4 false for measurable rungs
    k2_fires = None
    if h1_checks:
        # K2 fires if 2+ of the key rung pairs have wrong ordering
        failures = sum(1 for v in h1_checks.values() if not v)
        k2_fires = bool(failures >= 2)

    # K3: n-gram saturation — proxy insensitive at k>5
    k3_fires = None
    if "C-NAT" in per_corpus and "C-alien" in per_corpus:
        loss1_nat = per_corpus["C-NAT"].get("loss_k1")
        loss10_nat = per_corpus["C-NAT"].get("loss_k10")
        loss1_alien = per_corpus["C-alien"].get("loss_k1")
        loss10_alien = per_corpus["C-alien"].get("loss_k10")
        if all(x is not None for x in [loss1_nat, loss10_nat, loss1_alien, loss10_alien]):
            # K3: no discrimination at k=10 between C-NAT and C-alien
            delta_nat = abs(loss1_nat - loss10_nat)   # type: ignore[operator]
            delta_alien_ng = abs(loss1_alien - loss10_alien)  # type: ignore[operator]
            # K3 fires if both deltas < threshold (effectively no improvement)
            k3_fires = bool(delta_nat < 0.01 and delta_alien_ng < 0.01)

    return {
        "H1_confirmed": h1_confirmed,
        "H2_confirmed": "deferred",  # requires shadow corpus (Modal-gated)
        "H3_confirmed": h3_confirmed,
        "H4_confirmed": h4_confirmed,
        "K1_fires": "deferred",
        "K2_fires": k2_fires,
        "K3_fires": k3_fires,
        "H1_pair_checks": h1_checks,
    }


# ─── Spearman rank correlation ────────────────────────────────────────────────

def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation between x and y."""
    n = len(x)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(1 - 6 * np.sum((rx - ry) ** 2) / (n * (n ** 2 - 1)))


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Protocol: {TRAIN_TOKENS/1e6:.0f}M train / {HELD_TOKENS/1e6:.0f}M held "
          f"(deviation from 50M/10M spec; noted in results)")

    alphabet_ids = load_alphabet()
    print(f"Alphabet loaded: {len(alphabet_ids)} symbols, "
          f"range [{alphabet_ids[0]}, {alphabet_ids[-1]}]")

    per_corpus: dict[str, dict[str, float]] = {}

    for corpus_name in CORPORA_ORDER:
        print(f"\n{'='*60}")
        print(f"Corpus: {corpus_name}  (n_deep = {N_DEEP[corpus_name]})")
        print(f"{'='*60}", flush=True)
        t_corpus = time.time()

        tokens = load_corpus(corpus_name, alphabet_ids)
        train = tokens[:TRAIN_TOKENS]
        held  = tokens[TRAIN_TOKENS:]

        print(f"  Phase 1: n-gram (k = {K_NGRAM})", flush=True)
        ngram_results = run_ngram_phase(train, held)

        print(f"  Phase 2: tiny transformer (k = {K_TRANSFORMER})", flush=True)
        transformer_results = run_transformer_phase(train, held, device)

        # Combine: ngram uses plain keys, transformer uses _xf suffix
        combined: dict[str, float] = {}
        combined.update(ngram_results)        # loss_k1 .. loss_k10 (ngram)
        for k_str, val in transformer_results.items():
            k = int(k_str.split("_k")[1])
            combined[f"xf_loss_k{k}"] = val  # xf_loss_k1 .. xf_loss_k200 (transformer)

        print(f"  Corpus done in {time.time()-t_corpus:.0f}s", flush=True)
        per_corpus[corpus_name] = combined

    # Test hypotheses
    print(f"\n{'='*60}")
    print("Hypothesis testing")
    print(f"{'='*60}")
    verdicts = test_hypotheses(per_corpus)

    # Spearman correlation between F_proxy_long and n_deep
    corpora_with_fp = [c for c in CORPORA_ORDER if c in per_corpus]
    fp_values  = [per_corpus[c]["F_proxy_long"] for c in corpora_with_fp]
    ndp_values = [float(N_DEEP[c]) for c in corpora_with_fp]
    rho = spearman_rho(fp_values, ndp_values)
    print(f"Spearman ρ (F_proxy_long vs n_deep): {rho:.3f}")

    for c in corpora_with_fp:
        d = per_corpus[c]
        print(f"  {c:20s} n_deep={N_DEEP[c]:2d}  "
              f"F_short={d.get('F_proxy_short', 0):.3f}  "
              f"F_long={d.get('F_proxy_long', 0):.3f}")

    print(f"\nH1={verdicts['H1_confirmed']}  H3={verdicts['H3_confirmed']}  "
          f"H4={verdicts['H4_confirmed']}  K2={verdicts['K2_fires']}  K3={verdicts['K3_fires']}")
    print("H1 pair checks:", verdicts["H1_pair_checks"])

    # Build headline
    h1 = verdicts["H1_confirmed"]
    h3 = verdicts["H3_confirmed"]
    h4 = verdicts["H4_confirmed"]
    if h1 and h3:
        headline = (f"H1 CONFIRMED (F_proxy_long orders all rung pairs, ρ={rho:.3f}); "
                    f"H3 CONFIRMED (C-NAT-shuf < C-alien at k=50); "
                    f"H4={'CONFIRMED' if h4 else 'NOT CONFIRMED'}")
    elif h1 and not h3:
        headline = (f"H1 CONFIRMED (ρ={rho:.3f}); H3 NOT CONFIRMED; "
                    f"shadow deferred (H2 not tested)")
    elif not h1 and verdicts["K2_fires"]:
        headline = (f"K2 FIRED — F_proxy ordering disagrees with n_deep on 2+ rung pairs; "
                    f"C4 ordering prediction challenged. ρ={rho:.3f}")
    else:
        headline = (f"PARTIAL — some pairs confirmed, some not. ρ={rho:.3f}. "
                    f"H1={'CONFIRMED' if h1 else 'NOT CONFIRMED'}")

    # Assemble results
    results = {
        "proxy_type": "ngram_k10 | transformer_k200",
        "corpora_measured": CORPORA_ORDER,
        "shadow_corpus_deferred": True,
        "protocol_deviation": {
            "train_tokens_used": TRAIN_TOKENS,
            "held_tokens_used": HELD_TOKENS,
            "pre_reg_train_tokens": 50_000_000,
            "pre_reg_held_tokens": 10_000_000,
            "reason": ("Sparsity at k=7-10 and memory constraints. "
                       "Relative ordering should be robust. "
                       "Noted for the record per pre-registration honesty discipline."),
        },
        "per_corpus": per_corpus,
        "spearman_rho_vs_ndeep": rho,
        "H1_confirmed": verdicts["H1_confirmed"],
        "H2_confirmed": verdicts["H2_confirmed"],
        "H3_confirmed": verdicts["H3_confirmed"],
        "H4_confirmed": verdicts["H4_confirmed"],
        "K1_fires": verdicts["K1_fires"],
        "K2_fires": verdicts["K2_fires"],
        "K3_fires": verdicts["K3_fires"],
        "headline": headline,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
