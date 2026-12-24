"""Backend-free parts of generation: prompt format, stop rule, sampling, the calculator check and the decode loop.

Used by the CUDA (PyTorch) and Apple-silicon (MLX) runners. No torch or mlx import here.
"""
import re
import ast
import operator

PROMPT = "Q: {question}\nA:"
# The model writes past its answer: it invents a next question or answer options. The answer ends where a new line
# opens Q / A-E / Question / Answer followed by a colon.
CUT = re.compile(r"\n\s*(?:Q|A|B|C|D|E|Question|Answer)\s*:")
RECOMMENDED = {"temperature": 0.8, "top_k": 20, "top_p": 0.8}


def qa_prompt(question):
    return PROMPT.format(question=question.strip())


def cut_answer(text):
    m = CUT.search(text)
    return (text[:m.start()] if m else text).strip()


# ---- GSM8K, 8-shot "Question: / Answer:" format (the protocol behind the published GSM8K numbers) ----
def gsm8k_prompt(shots, question):
    p = ""
    for sq, sa in shots:
        p += f"Question: {sq}\nAnswer: {re.sub(r'<<[^>]*>>', '', sa).strip()}\n\n"
    return p + f"Question: {question}\nAnswer:"


def gsm8k_gold(answer):
    m = re.search(r"####\s*(-?[\d,]+\.?\d*)", answer)
    return float(m.group(1).replace(",", "")) if m else None


def last_number(text):
    for x in reversed(re.findall(r"-?\d[\d,]*\.?\d*", text)):
        try:
            return float(x.replace(",", "").rstrip("."))
        except ValueError:
            pass
    return None


def cut_at_next_question(text):
    return text[:text.index("\nQuestion:")] if "\nQuestion:" in text else text


# ---- sampling for one row of logits (numpy; the CUDA runner uses the same rule in torch) ----
def sample_numpy(logits, temperature, top_k, top_p, rng):
    """temperature, then top-k, then top-p inside the top-k (a token is kept while the probability mass before it is <= top_p)."""
    import numpy as np
    z = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-4)
    k = min(top_k, z.shape[-1]) if top_k and top_k > 0 else z.shape[-1]
    idx = np.argpartition(-z, k - 1)[:k]
    idx = idx[np.argsort(-z[idx], kind="stable")]
    v = z[idx]
    p = np.exp(v - v.max())
    p /= p.sum()
    p = np.where(np.cumsum(p) - p > top_p, 0.0, p)
    p /= p.sum()
    return int(idx[rng.choice(len(idx), p=p)])


# ---- calculator v3 (inference-time verify-and-correct; unchanged from the evaluation harness) ----
# When the decoded text ends in "number (op number)+ =", the expression is evaluated; if the number the model then
# writes differs, the model state is rolled back and the right number (formatted like the model's) is inserted.
NUM = r"[$£]?\d[\d,]*(?:\.\d+)?"
OP = r"\s*[-+*/×÷xX]\s*"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return float(n.value)
    if isinstance(n, ast.BinOp) and type(n.op) in OPS:
        return OPS[type(n.op)](ev(n.left), ev(n.right))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return -ev(n.operand)
    raise ValueError


def clean(s):
    return re.sub(r"[$£,]", "", s).replace("×", "*").replace("÷", "/").replace("x", "*").replace("X", "*")


def calc_value(expr):
    return ev(ast.parse(clean(expr), mode="eval").body)


TRIG = re.compile(rf"(?<![\w.)(%])({NUM}(?:{OP}{NUM})+)\s*=\s*$")
PRE_BAD = re.compile(r"([-+*/×÷^(%=<>]|\bof|\b[a-zA-Z])$")
RHS = re.compile(r"(\s*)([$£]?)(\s*)(-?\d[\d,]*(?:\.\d+)?)")
CHAIN = re.compile(r"\s*[-+*/×÷]\s*|\s+[xX]\s+")


def trigger(d):
    m = TRIG.search(d)
    if not m or PRE_BAD.search(d[:m.start()].rstrip()):
        return None
    if m.group(1).count("/") + m.group(1).count("÷") >= 2:
        return None
    try:
        return m.group(1), calc_value(m.group(1))
    except Exception:
        return None


def close(v, ref, dec):
    tol = max(1e-6 * abs(ref), 1e-9) if dec is None else 10.0 ** (-dec)
    return abs(v - ref) < tol


def fmt_like(v, model_num):
    dec = len(model_num.split(".")[1]) if "." in model_num else 0
    commas = "," in model_num
    if dec > 0:
        return f"{v:,.{dec}f}" if commas else f"{v:.{dec}f}"
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}" if commas else str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def resolve(act, d):
    rhs = d[act["start"]:]
    m = RHS.match(rhs)
    if not m:
        return None if rhs.strip() in ("", "$", "£", "-", "$-", "£-") else ("abandon", rhs[:24])
    rest = rhs[m.end():]
    if rest in ("", "."):
        return None
    if CHAIN.match(rest):
        cut = [j for j in (rhs.find("=", m.end()), rhs.find("\n", m.end())) if j != -1]
        if not cut:
            return None
        expr = rhs[m.start(2):min(cut)].strip()
        try:
            v = calc_value(expr)
        except Exception:
            return ("abandon", expr[:24])
        return ("chain_ok" if close(v, act["lhs"], None) else "chain_mismatch", expr[:40])
    if rest.lstrip().startswith("%"):
        return ("abandon", "percent")
    num = m.group(4)
    try:
        v = float(num.replace(",", ""))
    except ValueError:
        return ("abandon", num)
    dec = len(num.split(".")[1]) if "." in num else 0
    if close(v, act["lhs"], dec):
        return ("ok", num)
    if act["lhs"] < 0 and close(v, -act["lhs"], dec):
        return ("ok_magnitude", num)
    return ("wrong", {"model": num, "insert": m.group(1) + m.group(2) + m.group(3) + fmt_like(act["lhs"], num)})


# ---- the decode loop (the evaluation harness's loop, backend-free) ----
def decode_loop(first, feed, pick, decode, encode_insert, snapshot, restore, *, max_new_tokens=400, calculator=False,
                stop_ids=(), stop_strings=("\nQ:", "\nQuestion:"), hash_rule=False):
    """first: the token picked after the prompt; feed(t) -> logits after feeding token t; pick(logits) -> token;
    decode(ids) -> text; encode_insert(text) -> token ids or None; snapshot() / restore(s): model state.
    Token ids are tokenizer ids. Returns (ids, calculator log)."""
    o, log = [first], []
    if first in stop_ids:
        return o, log
    queue, act, snap, steps = [], None, None, 0
    t = first
    while len(o) < max_new_tokens and steps < 2 * max_new_tokens:
        steps += 1
        nxt = pick(feed(t))
        forced = bool(queue)
        t = queue.pop(0) if forced else nxt
        o.append(t)
        if t in stop_ids:
            break
        if calculator and not forced and not queue:
            d = decode(o)
            if act:
                r = resolve(act, d)
                if r:
                    kind, info = r
                    if kind == "wrong":
                        ins = encode_insert(info["insert"])
                        if ins:
                            restore(snap)
                            del o[act["len"]:]
                            t = o[-1]
                            queue = list(ins)
                            log.append({"expr": act["expr"], "action": "corrected", "model": info["model"], "inserted": info["insert"].strip()})
                            act = None
                            continue
                        kind, info = "insert_oov", info["insert"]
                    log.append({"expr": act["expr"], "action": kind, "model": info})
                    act = None
            if act is None:
                tg = trigger(d)
                if tg:
                    snap = snapshot()
                    act = {"len": len(o), "lhs": tg[1], "expr": tg[0], "start": len(d)}
        if len(o) % 8 == 0:
            dd = decode(o)
            if any(s in dd for s in stop_strings):
                break
            if hash_rule and "####" in dd and len(dd) - dd.index("####") > 14:
                break
    return o, log
