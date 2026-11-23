import numpy as np
import torch

from task1_compress import compress as C
from task1_compress.apply import _fold

NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def test_eligible_enumeration_counts_tied_once(model):
    rep = C.eligible_report(model, NAMES)
    assert rep["tied_embeddings"]
    assert rep["n_eligible_matrices"] == 2 * 7
    total = rep["n_eligible_weights"] + rep["n_uncompressed_params"]
    assert total == rep["n_total_params_dedup"]
    emb = model.get_input_embeddings().weight.numel()
    # the tied embedding / LM head is counted exactly once
    assert sum(p.numel() for p in model.parameters()) == rep["n_total_params_dedup"]
    assert rep["n_uncompressed_params"] >= emb


def test_rowwise_mask_exact_counts():
    s = torch.rand(37, 64)
    for z in (0, 1, 36, 37 * 16, 37 * 64 - 5):
        keep = C.rowwise_mask(s, z)
        assert (~keep).sum().item() == z
        per_row = (~keep).sum(1)
        assert per_row.max() - per_row.min() <= 1
    keep = C.rowwise_mask(s, 37 * 16)
    # pruned weights are the lowest-scored ones in their row
    for r in range(37):
        assert s[r][~keep[r]].max() <= s[r][keep[r]].min()


def test_nm_mask_2_4():
    s = torch.rand(8, 32)
    keep = C.nm_mask(s)
    assert keep.view(8, 8, 4).sum(-1).eq(2).all()


def test_integer_split():
    w = [10.3, 5.5, 4.2]
    out = C.integer_split(20, w)
    assert out.sum() == 20 and all(abs(o - x) < 1 for o, x in zip(out, w))


def test_quantizer_and_packing_roundtrip():
    torch.manual_seed(0)
    W = torch.randn(16, 256) * 0.05
    for b in (2, 3, 4, 8):
        W_hat, q, s, z = C.quantize(W, b, 128)
        assert q.max() <= 2 ** b - 1
        rec = (s.float()[:, :, None] * (q.view(16, 2, 128).float() - z.float()[:, :, None])).view(16, 256)
        assert torch.allclose(rec, W_hat.float(), atol=1e-6)
        # error bounded by ~half a step per group (FP16 rounding of s can push range ends slightly past it)
        step = s.float().repeat_interleave(128, 1)
        assert ((W - W_hat).abs() <= 0.75 * step + 1e-6).all()
        buf = C.pack_codes(q, b)
        assert np.array_equal(C.unpack_codes(buf, b, q.numel()), q.flatten().numpy())
        assert C.serialize_matrix(W, b, 128) == C.quant_bytes(16, 256, b, 128)["total"]


def test_sparse_bytes():
    assert C.sparse_bytes(16, 8) == 2 + 16
    assert C.sparse_bytes(17, 0) == 3


def test_awq_fold_preserves_function(model, device):
    ids = torch.randint(0, 160, (2, 24), device=device)
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        cfg = model.config
        nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
        track = {(li, p): {"r": torch.ones(C.linear(model, li, p).weight.shape[0], device=device),
                           "c": torch.ones(C.linear(model, li, p).weight.shape[1], device=device)}
                 for li in range(2) for p in NAMES}
        g = torch.Generator().manual_seed(1)
        for li in range(2):
            for grp, n in (("qkv", 64), ("o", nkv * hd), ("gate_up", 64), ("down", 128)):
                s = torch.rand(n, generator=g) * 3 + 0.2
                _fold(model, li, grp, s, nh, nkv, hd, track)
        new = model(input_ids=ids).logits
    assert (new - ref).abs().max().item() < 1e-3


def test_awq_alpha0_is_rtn():
    torch.manual_seed(0)
    X = torch.randn(64, 256)
    W = torch.randn(32, 256) * 0.05
    a, s, table = C.awq_search(X, [W], X.abs().mean(0), [0.0, 0.5, 1.0], 4)
    assert table[0]["alpha"] == 0.0
    rtn = C.quantize(W, 4)[0]
    num, den = C.rel_output_error(X, W, rtn)
    assert abs(table[0]["err"] - num) / num < 1e-4
    assert min(t["err"] for t in table) <= table[0]["err"]
