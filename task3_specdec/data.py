"""Task 3 prompts, chat formatting, answer extraction and the deterministic distillation schedule."""
import random
import re

from common.io import course_file, read_jsonl

MATH, SHORT = "math", "short"


def chat_ids(tok, text):
    """User-only chat turn (Qwen2.5 default system turn), same rendering as the course prefix-bank script."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)


def eos_ids(tok, cfg):
    return [tok.convert_tokens_to_ids(t) for t in cfg["eos_tokens"]]


def train_prompts(cfg):
    g = sorted(read_jsonl(course_file(cfg, cfg["data"]["gsm8k_train"])), key=lambda r: r["order"])
    s = read_jsonl(course_file(cfg, cfg["data"]["short_train"]))
    assert len(g) == 500 and len(s) == 300
    math = [{"id": f"GSM8K-train-{r['order']:04d}", "domain": MATH, "text": r["example"]["question"],
             "source_row_index": r["source_row_index"]} for r in g]
    short = [{"id": r["id"], "domain": SHORT, "text": r["input"], "family": r["family"]} for r in s]
    return {MATH: math, SHORT: short}


def test_prompts(cfg):
    """120 held-out prompts; IDs match the course prefix banks (GSM8K-%04d by manifest order)."""
    g = sorted(read_jsonl(course_file(cfg, cfg["data"]["gsm8k_test"])), key=lambda r: r["order"])
    s = read_jsonl(course_file(cfg, cfg["data"]["short_test"]))
    assert len(g) == 60 and len(s) == 60
    out = [{"id": f"GSM8K-{r['order']:04d}", "domain": MATH, "workload": "math", "text": r["example"]["question"],
            "gold": gsm8k_gold(r["example"]["answer"])} for r in g]
    out += [{"id": r["id"], "domain": SHORT, "workload": r["split"], "text": r["input"], "gold": r["answer"],
             "family": r["family"]} for r in s]
    return out


def check_disjoint(cfg):
    tr, te = train_prompts(cfg), test_prompts(cfg)
    tr_text = {p["text"] for v in tr.values() for p in v}
    assert not tr_text & {p["text"] for p in te}, "training and held-out prompts overlap"
    return True


def workload_of(pid):
    if pid.startswith("GSM8K"):
        return "math"
    return "familiar" if "familiar" in pid else "shifted"


# ----------------------------------------------------------------------------- answers
def gsm8k_gold(ans):
    return _norm_num(ans.split("####")[-1])


def _norm_num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_math(text):
    """\\boxed{...} (last) > 'answer is X' > last number. Returns (answer or None, rule)."""
    b = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if b:
        n = _NUM.findall(b[-1])
        return (_norm_num(n[-1]) if n else b[-1].strip()), "boxed"
    m = re.findall(r"answer is[:\s]*\$?(-?\d[\d,]*(?:\.\d+)?)", text, flags=re.I)
    if m:
        return _norm_num(m[-1]), "answer_is"
    n = _NUM.findall(text)
    return (_norm_num(n[-1]), "last_number") if n else (None, "none")


def short_scores(text, gold):
    t = text.strip()
    strict = t.strip(" .\"'`") == gold
    return {"exact_format": int(strict), "contains": int(gold.lower() in t.lower())}


# ----------------------------------------------------------------------------- schedule
class Schedule:
    """Deterministic presentation order: seeded permutation per category, cycled; next category = the one
    with the smaller fraction of its teacher-scored-token quota filled (ties -> math)."""

    def __init__(self, prompts, seed, quota):
        self.prompts, self.quota = prompts, quota
        self.perm = {}
        for c in (MATH, SHORT):
            idx = list(range(len(prompts[c])))
            random.Random(f"PA4-T3-schedule:{seed}:{c}").shuffle(idx)
            self.perm[c] = idx
        self.ptr = {MATH: 0, SHORT: 0}
        self.done = {MATH: 0, SHORT: 0}

    def finished(self):
        return all(self.done[c] >= self.quota[c] for c in self.quota)

    def next(self):
        open_c = [c for c in (MATH, SHORT) if self.done[c] < self.quota[c]]
        c = min(open_c, key=lambda c: (self.done[c] / self.quota[c], c != MATH))
        k = self.ptr[c]
        self.ptr[c] += 1
        n = len(self.perm[c])
        return c, k, self.prompts[c][self.perm[c][k % n]], k // n      # category, presentation idx, prompt, cycle

    def remaining(self, c):
        return self.quota[c] - self.done[c]
