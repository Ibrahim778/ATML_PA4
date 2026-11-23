"""Part C5 systems benchmark: packed KV-cache encode / decode cost and decode-step latency.

python -m task2_attention.kv_bench --config configs/task2_attention.yaml

For batch sizes {1, 8} x context lengths {2048, 4096}, with Qwen2.5-1.5B-Instruct cache shapes
(28 layers x 2 KV heads x 128) filled with fixed-seed FP16 Gaussian K/V (timing does not depend on the
values), measure over `reps` warmed-up CUDA-synchronised repetitions:
  * pack time (quantize + bit-pack every layer's K and V) and unpack time (unpack + dequantize) for
    INT4 token-wise, INT4 channel-K/token-V and INT2 channel-K/token-V (hybrid's low-precision layout);
  * serialized bytes (payload + FP16 scale/offset) vs the formula, and the GPU bytes actually allocated
    by the packed tensors vs the dequantized FP16 cache;
  * one-token decode-step latency with the FP16 cache, and unpack-all-layers + the same decode step
    (the deployable path when the cache is stored packed and SDPA needs FP16).
"""
import argparse

import torch

from common.io import load_yaml, write_json, write_jsonl
from common.runtime import bench, env_record, free_cuda, get_device, load_model, summarize_ms, sync
from task2_attention import kv_cache as K

LAYOUTS = {"int4_tokenwise": (4, "token"), "int4_ck_tv": (4, "channel"), "int2_ck_tv": (2, "channel")}


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task2_attention.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    kc, bc = cfg["kv"], cfg["kv"]["bench"]
    dev = get_device(cfg)
    model = load_model(kc["model_id"], dev)
    mc = model.config
    nl, hkv, dh = mc.num_hidden_layers, mc.num_key_value_heads, mc.hidden_size // mc.num_attention_heads
    C = K.channels(model)
    rows = []
    for B in bc["batch_sizes"]:
        for L in bc["lengths"]:
            g = torch.Generator(device="cpu").manual_seed(cfg["seed"] + L + B)
            kv = [(torch.randn(B, hkv, L, dh, generator=g).half().to(dev), torch.randn(B, hkv, L, dh, generator=g).half().to(dev))
                  for _ in range(nl)]
            Lq = (L // K.G) * K.G
            nxt = torch.zeros(B, 1, dtype=torch.long, device=dev)
            pos = torch.full((B, 1), L, dtype=torch.long, device=dev)
            cpos = torch.tensor([L], device=dev)

            def step(cache):
                model(input_ids=nxt, past_key_values=cache, position_ids=pos, cache_position=cpos, use_cache=True)
                cache.crop(L)

            fp16_cache = K.make_cache([(k.clone(), v.clone()) for k, v in kv])
            fp16_ms = bench(lambda: step(fp16_cache), bc["warmup"], bc["reps"])
            fp16_bytes = sum(k.numel() * 2 + v.numel() * 2 for k, v in kv)
            rows.append({"B": B, "L": L, "layout": "fp16", "decode_step_ms": summarize_ms(fp16_ms),
                         "serialized_bytes": fp16_bytes, "gpu_allocated_bytes": fp16_bytes})
            del fp16_cache
            for name, (bits, lay) in LAYOUTS.items():
                enc = lambda: [(K.Packed(k[:, :, :Lq], bits, lay), K.Packed(v[:, :, :Lq], bits, "token")) for k, v in kv]
                sync(); before = torch.cuda.memory_allocated() if dev.type == "cuda" else 0
                packed = enc()
                sync(); after = torch.cuda.memory_allocated() if dev.type == "cuda" else 0
                ser = sum(pk.nbytes + pv.nbytes for pk, pv in packed) + B * K.bytes_fp16(C, L - Lq)
                ser_formula = B * K.bytes_quant(C, L, bits)
                pack_ms = bench(enc, bc["warmup"], bc["reps"])
                dec = lambda: [(pk.decode(), pv.decode()) for pk, pv in packed]
                unpack_ms = bench(dec, bc["warmup"], bc["reps"])

                def unpack_and_step():
                    d = dec()
                    c = K.make_cache([(torch.cat([dk, k[:, :, Lq:]], 2), torch.cat([dv, v[:, :, Lq:]], 2))
                                      for (dk, dv), (k, v) in zip(d, kv)])
                    step(c)

                full_ms = bench(unpack_and_step, bc["warmup"], bc["reps"])
                rows.append({"B": B, "L": L, "layout": name, "bits": bits, "pack_ms": summarize_ms(pack_ms),
                             "unpack_dequant_ms": summarize_ms(unpack_ms), "unpack_plus_decode_step_ms": summarize_ms(full_ms),
                             "fp16_decode_step_ms": summarize_ms(fp16_ms),
                             "serialized_bytes": ser, "formula_bytes": ser_formula,
                             "gpu_allocated_packed_bytes": after - before, "dequantized_fp16_bytes": fp16_bytes,
                             "note": "values are dequantized to FP16 before ordinary SDPA; packed bytes are storage, not attention memory"})
                print(f"[kv_bench] B={B} L={L} {name}: pack {rows[-1]['pack_ms']['mean']:.2f} ms unpack "
                      f"{rows[-1]['unpack_dequant_ms']['mean']:.2f} ms step {rows[-1]['unpack_plus_decode_step_ms']['mean']:.2f} "
                      f"vs fp16 {rows[-1]['fp16_decode_step_ms']['mean']:.2f} ms", flush=True)
                del packed
                free_cuda()
            del kv
            free_cuda()
    write_jsonl("results/task2/kv/bench.jsonl", rows)
    write_json("results/task2/kv/bench_env.json", env_record({"reps": bc["reps"], "warmup": bc["warmup"],
                                                               "values": "fixed-seed Gaussian FP16"}))


if __name__ == "__main__":
    main()
