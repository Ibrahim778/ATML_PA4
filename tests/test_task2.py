import torch

from task2_attention import kv_cache as K
from task2_attention import ops
from task2_attention.mqar_model import MQARModel, delta_attention, linear_attention

MQ = {"T": 256, "vocab": 256, "n_classes": 64, "d_model": 128, "n_heads": 4, "n_layers": 2, "mlp_mult": 4,
      "window": 64, "dilation": 4, "dilated_positions": 64, "topk": 64}


def _qkv(L, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 2, L, d, generator=g, dtype=torch.float64) for _ in range(3)]


def test_tiled_matches_dense_all_tiles():
    q, k, v = _qkv(200)
    ref = ops.dense_attention(q, k, v)
    for t in (16, 32, 64, 128, 256):
        assert (ops.tiled_attention(q, k, v, t, t) - ref).abs().max() < 1e-10
    assert (ops.tiled_attention(q, k, v, 32, 64) - ref).abs().max() < 1e-10


def test_sdpa_matches_dense():
    q, k, v = [x.float() for x in _qkv(128)]
    assert (ops.sdpa_attention(q, k, v) - ops.dense_attention(q, k, v)).abs().max() < 1e-4


def test_causality_and_masked_rows():
    q, k, v = _qkv(64)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 40:] += 5
    v2[:, :, 40:] -= 5
    for f in (ops.dense_attention, lambda a, b, c: ops.tiled_attention(a, b, c, 16, 16)):
        assert torch.equal(f(q, k, v)[:, :, :40], f(q, k2, v2)[:, :, :40])
    km = torch.ones(1, 64, dtype=torch.bool)
    km[:, :10] = False
    o = ops.dense_attention(q, k, v, key_mask=km)
    assert torch.isfinite(o).all() and (o[:, :, :10] == 0).all()


def test_linear_and_delta_match_recurrence():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 1, 12, 4, generator=g, dtype=torch.float64) for _ in range(3))
    fq, fk = torch.nn.functional.elu(q) + 1, torch.nn.functional.elu(k) + 1
    S, z, outs = torch.zeros(4, 4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64), []
    for t in range(12):
        S = S + fk[0, 0, t, :, None] * v[0, 0, t, None, :]
        z = z + fk[0, 0, t]
        outs.append(fq[0, 0, t] @ S / (fq[0, 0, t] @ z + 1e-6))
    assert (linear_attention(q, k, v)[0, 0] - torch.stack(outs)).abs().max() < 1e-9
    # delta rule, beta = 1, orthonormal keys: querying a stored key returns its LATEST value exactly
    eye = torch.eye(4, dtype=torch.float64)
    kk = torch.stack([eye[0], eye[1], eye[2], eye[1], eye[3]])[None, None]       # key e1 rewritten at t=3
    vv = torch.randn(1, 1, 5, 4, generator=g, dtype=torch.float64)
    qq = torch.stack([eye[0]] * 4 + [eye[1]])[None, None]
    o = delta_attention(qq, kk, vv, torch.ones(1, 1, 5, dtype=torch.float64))
    assert (o[0, 0, 4] - vv[0, 0, 3]).abs().max() < 1e-9
    assert (o[0, 0, 2] - vv[0, 0, 0]).abs().max() < 1e-9


def test_mqar_all_operators_shapes():
    x = torch.randint(0, 256, (2, 256))
    for attn in ("dense", "window", "dilated", "linear", "delta"):
        m = MQARModel(MQ, attn)
        assert m(x).shape == (2, 256, 64)
    m = MQARModel(MQ, "dense")
    for a in ("window", "topk"):
        assert m(x, attn=a).shape == (2, 256, 64)


def test_window_receptive_field():
    from task2_attention.mqar_model import dilated_mask, window_mask
    w = window_mask(256, 64, "cpu")
    assert w.sum(1).max() == 64 and not w[100, 36] and w[100, 37]
    d = dilated_mask(256, 64, 4, 64, 4, "cpu")
    assert d[2, 255].sum() == 64 and d[2, 255, 3] and not d[2, 255, 2]


def test_kv_packing_and_bytes():
    g = torch.Generator().manual_seed(0)
    k = torch.randn(1, 2, 128, 128, generator=g).half()
    for bits in (2, 4):
        for lay in ("token", "channel"):
            p = K.Packed(k, bits, lay)
            rec = p.decode()
            step = (k.float().amax() - k.float().amin()) / (2 ** bits - 1)
            assert (rec.float() - k.float()).abs().max() <= step
            assert p.nbytes == 2 * 128 * (128 // 64) * (64 * bits // 8 + 4)
    C = 3 * 2 * 128
    assert K.bytes_quant(C, 130, 4) == 2 * C * (2 * 36 + 2 * 2)
    assert K.bytes_fp16(C, 10) == 4 * C * 10
    nf, b = K.hybrid_fp16_count(C, 3, 1000, K.bytes_quant(C, 1000, 4), 2, 72)
    assert (1000 - nf) % 64 == 0 and nf >= 72 and b <= K.bytes_quant(C, 1000, 4)


def test_full_retention_cache_edit_matches(model, device):
    ids = torch.randint(0, 160, (1, 40), device=device)
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, -5:].float()
        c = model(input_ids=ids[:, :35], use_cache=True).past_key_values
        allc = K.gather_cache(c, [torch.arange(35, device=device)] * 2)
        o = K.forward_append(model, allc, ids[:, 35:], 35).logits[0].float()
    assert (o - full).abs().max() < 1e-4


def test_eviction_keeps_absolute_positions(model, device):
    """Dropping positions and appending must equal attending only to the kept keys at their old positions."""
    ids = torch.randint(0, 160, (1, 30), device=device)
    keep = torch.tensor([0, 1, 2, 10, 11, 20, 21, 22, 23, 24], device=device)
    with torch.no_grad():
        c = model(input_ids=ids[:, :25], use_cache=True).past_key_values
        ev = K.gather_cache(c, [keep] * 2)
        o = K.forward_append(model, ev, ids[:, 25:26], 25).logits[0, -1].float()
        # reference: full-length prefix + explicit padding mask hiding the dropped keys
        mask = torch.zeros(1, 26, dtype=torch.long, device=device)
        mask[0, keep] = 1
        mask[0, 25] = 1
        c2 = model(input_ids=ids[:, :25], use_cache=True).past_key_values
        r = model(input_ids=ids[:, 25:26], past_key_values=c2, attention_mask=mask,
                  position_ids=torch.tensor([[25]], device=device)).logits[0, -1].float()
    assert (o - r).abs().max() < 1e-4


def test_question_scores_validate(model, device):
    ids = torch.randint(0, 160, (1, 50), device=device)
    with torch.no_grad():
        c = model(input_ids=ids[:, :40], use_cache=True).past_key_values
        cap = K.QueryCapture(model)
        K.forward_append(model, c, ids[:, 40:], 40)
        cap.remove()
        s, err = K.question_scores(model, cap, K.cache_tensors(c), 40, 40, validate_layer=1)
    assert s.shape == (2, 40) and err < 1e-3
    # attention mass on the context: non-negative and at most heads x question tokens
    assert (s >= 0).all() and (s.sum(1) <= 4 * 10 + 1e-3).all()
