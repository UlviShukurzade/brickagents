"""The loop every model in an exported agent goes round, and two small helpers for the terminal.

model_loop is copied into each exported agent.py as it is here, so it must read well on its own.
It does exactly what the app's runner does (runtime/runner.py), minus the app's live view; the
export tests check that the two send the same requests and take the same steps.
"""

from __future__ import annotations

from ..runtime import context
from ..runtime.rules import judge_instructions, looks_like_text_tool_call, route_instructions, spec_of
from ..runtime.knowledge import passages, search
from ..runtime.tools import check_args, run_tool
from .state import RunState, TurnLimit


def model_loop(r: RunState, mid: str, message: str | None, *, thread: str | None = None, parent: str | None = None,
               asked: str | None = None) -> str:
    """One model's turns until it answers.

    Each turn the model is sent everything again (its instructions, its tools, its whole
    conversation so far) and decides one thing: ask for tools, or answer. Tool results go
    back into its conversation, and it goes round again. A specialist goes round this same
    loop, in a fresh conversation of its own each time another model asks it.
    thread: whose conversation this is; parent: the tool call that asked a specialist."""
    thread = thread or mid
    brick = r.bricks[mid]
    p = brick["params"]
    hist = r.histories.setdefault(thread, [])
    if message is not None and (not hist or (hist[-1].get("role") == "assistant" and hist[-1].get("content") != message)):
        hist.append({"role": "user", "content": message})
    tools = {r.bricks[t]["params"].get("name"): (t, spec_of(r.bricks[t])) for t in brick["tools"]}
    specs = [s for _, s in tools.values()]
    memory = r.bricks[brick["memory"]]["params"] if brick.get("memory") else None
    docs = r.bricks[brick["knowledge"]]["params"] if brick.get("knowledge") else None
    pool = passages(docs.get("documents", "")) if docs else []
    provider = r.provider(mid)
    where = {"brick": mid, "thread": thread, "parent": parent}
    first = True
    while True:
        if r.turn - r.turn0 >= r.max_turns:        # the Stop brick's limit, for each message the agent answers
            raise TurnLimit()
        r.turn += 1
        turn = r.turn
        # with Documents: search them for the latest message, and paste the best passages in
        found = search(pool, context.query_of(hist), int(docs.get("top", 2))) if docs else None
        # what the model is sent: instructions, documents, tools, and the conversation (as much as Memory keeps)
        messages, parts, cut = context.build(str(p.get("instructions", "")), specs, hist, memory,
                                             limit=int(p.get("context", 8192)),
                                             opening="Request" if brick["type"] == "Specialist" else "Task",
                                             found=[t for _, t in found] if found is not None else None)
        r.emit("step_started", node="model", turn=turn, **where)
        r.emit("sent", turn=turn, parts=parts, cut=cut, limit=int(p.get("context", 8192)),
               est_tokens=sum(x["tokens"] for x in parts), **where, **({"asked": asked} if first and asked is not None else {}),
               **({"found": [i for i, _ in found]} if found is not None else {}))
        first = False
        reply = provider.chat(messages, specs, temperature=p.get("temperature"), seed=r.draw,
                              context=int(p.get("context", 8192)))
        calls = [{"id": f"call_{turn}_{i}", "name": c["name"], "arguments": c["arguments"]}
                 for i, c in enumerate(reply.tool_calls)]
        as_text = not calls and looks_like_text_tool_call(reply.text, list(tools))
        r.emit("model_call_finished", turn=turn, text=reply.text, thinking=reply.thinking, tool_calls=calls,
               tool_call_as_text=as_text, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
               latency_ms=reply.latency_ms, finish_reason=reply.finish_reason, cached=reply.cached, **where)
        r.totals["prompt_tokens"] += reply.prompt_tokens or 0
        r.totals["completion_tokens"] += reply.completion_tokens or 0
        r.totals["model_ms"] += reply.latency_ms
        hist.append({"role": "assistant", "content": reply.text, **({"tool_calls": calls} if calls else {})})
        if not calls:                              # it answered: the loop is done
            r.totals["text_tool_calls"] += int(as_text)
            return reply.text
        for c in calls:                            # it asked for tools: the program runs them, not the model
            r.totals["tool_calls"] += 1
            tid, spec = tools.get(c["name"], (None, None))
            r.emit("step_started", node="tool", brick=tid, turn=turn, tool=c["name"], thread=thread, parent=parent)
            args, err = (None, f"there is no tool called '{c['name']}'") if spec is None \
                else check_args(spec, c["arguments"])
            dry = False
            if err:
                result, valid = f"Error: {err}", False
                r.totals["invalid_tool_calls"] += 1
            elif r.bricks[tid]["type"] == "Specialist":
                # a specialist: its own loop, from a fresh start, knowing only what it was asked
                r.asked[tid] = r.asked.get(tid, 0) + 1
                request = args.get("request", "")
                result = model_loop(r, tid, request, thread=f"{tid}#{r.asked[tid]}", parent=c["id"], asked=request)
                valid = True
                r.called.append(c["name"])
            else:
                result, dry = run_tool(r.bricks[tid]["params"], args, dry_run=r.dry_run, now=r.now)
                valid = True
                r.called.append(c["name"])
                r.totals["dry"] += int(dry)
            r.emit("tool_called", brick=tid, turn=turn, id=c["id"], name=c["name"],
                   arguments=args if valid else c["arguments"], result=result, valid=valid, dry=dry,
                   thread=thread, parent=parent)
            hist.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": result})


def ask_model(r: RunState, rid: str, message: str, purpose: str) -> str:
    """A Router or a Check that a model decides: one model call with its own instructions and the message.

    It's a turn like any other: it counts toward the limit, and it's written down, marked with its purpose
    ("route" or "check") so it is never taken for the agent's own answer."""
    p = r.bricks[rid]["params"]
    instructions = route_instructions(p) if purpose == "route" else judge_instructions(p)
    if r.turn - r.turn0 >= r.max_turns:
        raise TurnLimit()
    r.turn += 1
    turn = r.turn
    limit = int(p.get("context", 8192))
    messages, parts, cut = context.build(instructions, [], [{"role": "user", "content": message or ""}],
                                         None, limit=limit, opening="Message" if purpose == "route" else "The answer")
    where = {"brick": rid, "thread": rid, "parent": None, "purpose": purpose}
    r.emit("step_started", node="model", turn=turn, **where)
    r.emit("sent", turn=turn, parts=parts, cut=cut, limit=limit, est_tokens=sum(x["tokens"] for x in parts), **where)
    reply = r.provider(rid).chat(messages, [], temperature=p.get("temperature"), seed=r.draw, context=limit)
    r.emit("model_call_finished", turn=turn, text=reply.text, thinking=reply.thinking, tool_calls=[],
           tool_call_as_text=False, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
           latency_ms=reply.latency_ms, finish_reason=reply.finish_reason, cached=reply.cached, **where)
    r.totals["prompt_tokens"] += reply.prompt_tokens or 0
    r.totals["completion_tokens"] += reply.completion_tokens or 0
    r.totals["model_ms"] += reply.latency_ms
    return reply.text


def ask_in_terminal(brick: str, show: str) -> bool:
    """A Human check, in the terminal: show what's about to happen, and ask."""
    print(f"\n--- Human check ({brick}) ---\n{show}\n")
    return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


def say(e: dict) -> None:
    """Print one step as it happens, in plain words."""
    who = e.get("brick") or ""
    if e["type"] == "model_call_finished":
        calls = ", ".join(c["name"] for c in e["tool_calls"])
        print(f"turn {e['turn']} · {who}: " + (f"asks for {calls}" if calls else "answers"))
    elif e["type"] == "tool_called":
        print(f"         {e['name']} → {str(e['result'])[:100]}")
    elif e["type"] == "routed":
        print(f"         {who} goes {e['route']}")
    elif e["type"] == "error":
        print(f"error: {e['message']}")
