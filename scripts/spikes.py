"""M0 spikes: what a provider really gives us. Prints plain findings.

    python3 scripts/spikes.py --model lmstudio:google/gemma-4-12b-qat

1. Logprobs: does it return word likelihoods, and do they cover the tool call?
2. Seeds: does the same seed give the same reply? Do different seeds differ?
3. Token counts: does the prompt count stay right when the same prompt is sent again (cache reuse)?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from providers import make  # noqa: E402
from record import context_parts  # noqa: E402
from tasks import TASKS  # noqa: E402


def fingerprint(r) -> str:
    return json.dumps({"text": r.text, "calls": [(c["name"], c["arguments"]) for c in r.tool_calls]}, sort_keys=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--extra", type=json.loads, default=None)
    a = ap.parse_args(argv)
    p = make(a.model, a.extra)
    task = TASKS["bookshop"]
    msgs = [{"role": "system", "content": task["instructions"]}, {"role": "user", "content": task["task"]}]
    out = {}

    print("1. Logprobs")
    try:
        r = p.chat(msgs, task["tools"], temperature=0.7, seed=1, context=a.context, logprobs=True)
        lp = r.logprobs or []
        toks = "".join(x.get("token", "") for x in lp)[:200] if isinstance(lp, list) else str(lp)[:200]
        out["logprobs"] = {"returned": bool(lp), "count": len(lp) if isinstance(lp, list) else None,
                           "made_tool_call": bool(r.tool_calls), "tokens_seen": toks}
        print(f"   returned: {bool(lp)}; entries: {out['logprobs']['count']}; reply made a tool call: {bool(r.tool_calls)}")
        print(f"   tokens covered: {toks!r}")
    except Exception as e:  # noqa: BLE001
        out["logprobs"] = {"error": str(e)}
        print(f"   error: {e}")

    print("2. Seeds (temperature 0.7)")
    same = [p.chat(msgs, task["tools"], temperature=0.7, seed=7, context=a.context) for _ in range(3)]
    other = [p.chat(msgs, task["tools"], temperature=0.7, seed=s, context=a.context) for s in (8, 9, 10)]
    fs, fo = [fingerprint(r) for r in same], [fingerprint(r) for r in other]
    out["seeds"] = {"same_seed_identical": len(set(fs)) == 1, "distinct_replies_same_seed": len(set(fs)),
                    "distinct_replies_other_seeds": len(set(fo + fs[:1])),
                    "first_reply": fs[0][:200]}
    print(f"   same seed 3×: {len(set(fs))} distinct repl{'y' if len(set(fs)) == 1 else 'ies'}")
    print(f"   seeds 7–10: {len(set(fo + fs[:1]))} distinct replies")

    print("3. Token counts")
    r1 = p.chat(msgs, task["tools"], temperature=0, seed=1, context=a.context)
    r2 = p.chat(msgs, task["tools"], temperature=0, seed=1, context=a.context)
    est = sum(x["tokens"] for x in context_parts(msgs, task["tools"]))
    out["tokens"] = {"first": r1.prompt_tokens, "repeat": r2.prompt_tokens, "our_estimate": est,
                     "latency_ms": [r1.latency_ms, r2.latency_ms]}
    print(f"   provider count: {r1.prompt_tokens} then {r2.prompt_tokens} on repeat; our estimate {est}")
    print(f"   latency: {r1.latency_ms} ms then {r2.latency_ms} ms")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
