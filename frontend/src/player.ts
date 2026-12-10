// The player: turns a run's events into what the canvas shows at any moment.
// A run becomes a list of segments on a timeline: each model turn lasts as long as it really took,
// each tool step is held a little so you can see it, and the end is a single point.

import type { LivePartial } from './api'
import type { Checked, ModelCallFinished, PartKind, RunEvent, RunFinished, Sent, ToolCalled } from './events'

export const TOOL_HOLD = 1.4 // seconds a tool step stays on screen (tools themselves answer instantly)

/** What the parts are called in the trade, shown small next to the plain words. */
export const TECH: Record<string, string> = {
  instructions: 'system prompt',
  documents: 'retrieved context',
  tools: 'tool schemas',
  task: 'user message',
  user: 'user message',
  history: 'assistant message',
  tool_result: 'tool message',
}
const STEP_HOLD = 1.0 // a Router's choice or a person's answer

type SegBase = { turn: number; start: number; end: number; brick: string | null; pending?: boolean; replayed?: boolean; parent?: string | null }
export type Seg =
  | (SegBase & { kind: 'model'; sent: Sent; fin: ModelCallFinished; purpose?: 'route' | 'check' | null })
  | (SegBase & { kind: 'tool'; call: ToolCalled })
  | (SegBase & { kind: 'route'; route: string; target: string; by?: 'model'; reply?: string; message?: string })
  | (SegBase & { kind: 'said'; message: string; index: number; of: number })
  | (SegBase & { kind: 'check'; check: Checked })
  | (SegBase & { kind: 'waiting'; show: string })
  | (SegBase & { kind: 'human'; approved: boolean })
  | (SegBase & { kind: 'error'; message: string })
  | (SegBase & { kind: 'queued' })
  | (SegBase & { kind: 'done'; fin: RunFinished })

export type ModelSeg = Extract<Seg, { kind: 'model' }>
export type Move = { label: string; n: number; t: number }

export type Run = {
  draw: number
  task: string // what this run started from: the task, or a Conversation's messages one per line
  segs: Seg[]
  dur: number
  end: RunFinished
  finished: boolean // false while a live run is still going
  moves: Move[]
  tools: string[]
  limit: number
  maxTurns: number
}

const cache = new WeakMap<RunEvent[], Run>()

/** A live run so far: the model call in progress (its words streamed in), and how long it has been going. */
export type LiveInfo = { partial: LivePartial | null; now: number }

export function prep(events: RunEvent[], draw: number, live?: LiveInfo): Run {
  const hit = live ? undefined : cache.get(events)
  if (hit) return hit
  const segs: Seg[] = []
  let t = 0
  let sent: Sent | null = null
  let waiting: Extract<RunEvent, { type: 'waiting' }> | null = null
  let end: RunFinished | null = null
  let tools: string[] = []
  let limit = 8192
  let maxTurns = 8
  let task = ''
  let lastT = 0
  for (const e of events) {
    lastT = e.t
    const brick = e.brick ?? null
    if (e.type === 'run_started') {
      tools = e.tools
      task = e.task_text
      limit = e.context
      maxTurns = e.max_turns
    } else if (e.type === 'sent') sent = e
    else if (e.type === 'model_call_finished' && sent) {
      const d = e.replayed ? 0.35 : Math.max(0.8, e.latency_ms / 1000) // turns that came back as they were flash by
      segs.push({ kind: 'model', turn: e.turn, start: t, end: t + d, brick, sent, fin: e, replayed: e.replayed, parent: e.parent ?? null, purpose: e.purpose ?? null })
      sent = null
      t += d
    } else if (e.type === 'tool_called') {
      const hold = e.replayed ? 0.25 : live ? TOOL_HOLD / 2 : TOOL_HOLD // a live run shouldn't fall behind what is really happening
      segs.push({ kind: 'tool', turn: e.turn, start: t, end: t + hold, brick, call: e, replayed: e.replayed, parent: e.parent ?? null })
      t += hold
    } else if (e.type === 'routed') {
      segs.push({ kind: 'route', turn: 0, start: t, end: t + STEP_HOLD, brick, route: e.route, target: e.target, by: e.by, reply: e.reply, message: e.message })
      t += STEP_HOLD
    } else if (e.type === 'user_said') {
      // the person's next message arrives (a Conversation): it goes to the first model, from the start
      const d = e.replayed ? 0.25 : STEP_HOLD
      segs.push({ kind: 'said', turn: 0, start: t, end: t + d, brick: null, message: e.message, index: e.index, of: e.of, replayed: e.replayed })
      t += d
    } else if (e.type === 'checked') {
      const d = e.replayed ? 0.25 : STEP_HOLD
      segs.push({ kind: 'check', turn: 0, start: t, end: t + d, brick, check: e, replayed: e.replayed })
      t += d
    } else if (e.type === 'waiting') waiting = e
    else if (e.type === 'human') {
      const d = waiting ? Math.max(STEP_HOLD, e.t - waiting.t) : STEP_HOLD
      segs.push({ kind: 'human', turn: 0, start: t, end: t + d, brick, approved: e.approved })
      waiting = null
      t += d
    } else if (e.type === 'error') {
      segs.push({ kind: 'error', turn: e.turn ?? 0, start: t, end: t + 0.6, brick, message: e.message })
      t += 0.6
    } else if (e.type === 'run_finished') {
      end = e
      segs.push({ kind: 'done', turn: e.turns, start: t, end: t + 0.01, brick, fin: e })
    }
  }
  const finished = !!end
  if (!end && live && !events.length) {
    // waiting for its place in the queue: two runs go at a time on a model on this computer
    segs.push({ kind: 'queued', turn: 0, start: 0, end: 0.01, brick: null, pending: true })
  } else if (!end && live) {
    // still going: what is happening right now
    const elapsed = Math.max(0, live.now - lastT)
    if (sent) {
      const p = live.partial && live.partial.turn === sent.turn ? live.partial : null
      const fin: ModelCallFinished = {
        seq: -1, t: live.now, type: 'model_call_finished', turn: sent.turn, brick: sent.brick ?? null,
        text: p?.text ?? '', thinking: p?.thinking ?? '', tool_calls: [], tool_call_as_text: false,
        prompt_tokens: null, completion_tokens: null, latency_ms: Math.round(elapsed * 1000), finish_reason: null,
      }
      segs.push({ kind: 'model', turn: sent.turn, start: t, end: t + Math.max(0.3, elapsed), brick: sent.brick ?? null, sent, fin, pending: true, purpose: sent.purpose ?? null })
      t += Math.max(0.3, elapsed)
    } else if (waiting) {
      segs.push({ kind: 'waiting', turn: 0, start: t, end: t + Math.max(0.3, elapsed), brick: waiting.brick ?? null, show: waiting.show, pending: true })
      t += Math.max(0.3, elapsed)
    }
  }
  if (!end) {
    end = { seq: 0, t, type: 'run_finished', stop_reason: live ? 'stopped' : 'error', answer: null, passed: null, reasons: live ? [] : ['the recording is cut short'], turns: 0, seconds: t }
    if (!live) segs.push({ kind: 'done', turn: 0, start: t, end: t + 0.01, brick: null, fin: end })
  }
  const run: Run = { draw, task, segs, dur: t, end, finished: finished || !live, moves: [], tools, limit, maxTurns }
  run.moves = movesOf(run)
  if (!live) cache.set(events, run)
  return run
}

export function moveLabel(seg: ModelSeg): string {
  const calls = seg.fin.tool_calls ?? []
  if (calls.length) return calls.map((c) => c.name).join(' + ')
  return seg.fin.tool_call_as_text ? 'wrote the call as text' : 'answer'
}

function movesOf(run: Run): Move[] {
  const out: Move[] = []
  for (const s of run.segs) {
    if (s.parent) continue
    if (s.kind === 'model' && s.purpose) continue // a Router's or a Check's own call: the moves are the agents'
    if (s.kind === 'model') {
      const label = moveLabel(s)
      const prev = out[out.length - 1]
      if (prev && prev.label === label && label !== 'answer') {
        prev.n++
        prev.t = s.end
      } else out.push({ label, n: 1, t: s.end })
    }
    if (s.kind === 'error') out.push({ label: 'error', n: 1, t: s.end })
  }
  return out
}

/** In a Conversation, the turns before the message being answered at time c (the limit is per message). */
export function turnsBefore(run: Run, c: number): number {
  const said = [...run.segs].reverse().find((s) => s.kind === 'said' && s.start <= c)
  if (!said) return 0
  return Math.max(0, ...run.segs.filter((s): s is ModelSeg => s.kind === 'model' && s.start < said.start).map((s) => s.turn))
}

/**
 * The model turn that made a tool call (by the call's id), so the right wire carries it.
 * The latest such turn before `seg`: some models number their calls afresh every turn.
 */
export function askerOf(run: Run, callId: string | null | undefined, seg: Seg): ModelSeg | null {
  if (!callId) return null
  const i = run.segs.indexOf(seg)
  for (let j = (i < 0 ? run.segs.length : i) - 1; j >= 0; j--) {
    const s = run.segs[j]
    if (s.kind === 'model' && (s.fin.tool_calls ?? []).some((c) => c.id === callId)) return s
  }
  return null
}

/** Where a run stands at time c. */
export function at(run: Run, c: number) {
  const done = run.finished && c >= run.dur
  const last = run.segs[run.segs.length - 1]
  const active = done ? last : (run.segs.find((s) => c >= s.start && c < s.end) ?? (c >= run.dur ? last : run.segs[0]))
  const past = run.segs.filter((s) => s.end <= c)
  const lastModel = [...run.segs].reverse().find((s): s is ModelSeg => s.kind === 'model' && s.start <= c) ?? null
  return { done, active, past, lastModel, turn: lastModel?.turn ?? 0 }
}
export type At = ReturnType<typeof at>

// ---------------------------------------------------------------- what the model was sent
export const PART: Record<PartKind, { color: string; label: string; hatch?: boolean }> = {
  instructions: { color: '#f4834a', label: 'Instructions' },
  documents: { color: '#c8a27a', label: 'From the documents' },
  tools: { color: '#2fbfd0', label: 'Tool descriptions' },
  task: { color: '#94a3b8', label: 'Task' },
  user: { color: '#94a3b8', label: 'You' },
  history: { color: '#ee6aa7', label: 'Its earlier replies' },
  tool_result: { color: '#2fbfd0', label: 'Tool results', hatch: true },
}
export const partBg = (k: PartKind) =>
  PART[k]?.hatch ? `repeating-linear-gradient(135deg, ${PART[k].color} 0 3px, ${PART[k].color}88 3px 6px)` : (PART[k]?.color ?? '#666')

export type ScaledPart = { kind: PartKind; label: string; text: string; n: number }

/** The parts' local estimates, scaled so they add up to the model's own count. */
export function partsScaled(seg: ModelSeg): { total: number; parts: ScaledPart[] } {
  const parts = seg.sent.parts
  const est = parts.reduce((a, p) => a + p.tokens, 0) || 1
  const total = seg.fin.prompt_tokens || est
  const k = total / est
  return { total, parts: parts.map((p) => ({ kind: p.kind, label: p.label, text: p.text, n: Math.max(1, Math.round(p.tokens * k)) })) }
}
export const historyParts = (parts: ScaledPart[]) => parts.filter((p) => p.kind !== 'instructions' && p.kind !== 'tools' && p.kind !== 'documents')

export function argsText(a: unknown): string {
  if (a == null) return ''
  let v = a
  if (typeof v === 'string') {
    try {
      v = JSON.parse(v)
    } catch {
      return v as string
    }
  }
  if (typeof v !== 'object' || v === null) return String(v)
  return Object.entries(v as Record<string, unknown>)
    .map(([k, x]) => `${k}: ${JSON.stringify(x)}`)
    .join(', ')
}

export const stopWords = (e: RunFinished) =>
  e.stop_reason === 'answered'
    ? `it answered (turn ${e.turns})`
    : e.stop_reason === 'turn_limit'
      ? 'it hit the turn limit'
      : e.stop_reason === 'stopped'
        ? 'you stopped it'
        : e.stop_reason === 'rejected'
          ? 'a person said no'
          : e.stop_reason === 'check_failed'
            ? 'its answer never passed the Check'
            : 'something went wrong'

// ---------------------------------------------------------------- ten runs: the tree
export type TreeNode = {
  label: string
  depth: number
  runs: number[]
  ns: number[]
  children: TreeNode[]
  ends?: number[]
  y?: number
}

const DEEP = 6 // past this many moves, a branch only one run took folds into one leaf

export function treeOf(runs: Run[], c: number): TreeNode {
  const root: TreeNode = { label: 'start', depth: 0, runs: [], ns: [], children: [] }
  runs.forEach((r, i) => {
    let node = root
    node.runs.push(i)
    const moves = r.moves.filter((m) => m.t <= c)
    for (const [k, m] of moves.entries()) {
      if (node.depth >= DEEP && node.runs.length === 1) {
        const rest = moves.length - k
        const ch: TreeNode = { label: `+${rest} more step${rest === 1 ? '' : 's'}`, depth: node.depth + 1, runs: [i], ns: [1], children: [] }
        node.children.push(ch)
        node = ch
        break
      }
      let ch = node.children.find((x) => x.label === m.label)
      if (!ch) {
        ch = { label: m.label, depth: node.depth + 1, runs: [], ns: [], children: [] }
        node.children.push(ch)
      }
      ch.runs.push(i)
      ch.ns.push(m.n)
      node = ch
    }
    if (r.finished && c >= r.dur) (node.ends ||= []).push(i)
  })
  return root
}

/** One or two plain sentences about ten runs so far. */
export function summarySentence(runs: Run[], c: number, toolNames: string[]): string {
  const fin = runs.filter((r) => r.finished && c >= r.dur) // a live run still going hasn't finished, whatever the clock
  const n = runs.length
  if (!fin.length) {
    const started = runs.filter((r) => r.moves.some((m) => m.t <= c)).length
    return started
      ? `${n} runs of the same task, side by side. ${started} have made their first move.`
      : `${n} runs of the same task, with the same instructions and tools.`
  }
  const broke = fin.filter((r) => r.end.stop_reason === 'error' || r.end.stop_reason === 'stopped')
  const checked = fin.some((r) => r.end.passed != null)
  const right = fin.filter((r) => r.end.passed).length
  const answered = fin.filter((r) => r.end.stop_reason === 'answered').length
  const firsts: Record<string, number> = {}
  runs.forEach((r) => {
    const m = r.moves[0]
    if (m && m.t <= c) firsts[m.label] = (firsts[m.label] ?? 0) + 1
  })
  const [topFirst, topN] = Object.entries(firsts).sort((a, b) => b[1] - a[1])[0] ?? []
  let s = !checked
    ? fin.length < n
      ? `${fin.length} of ${n} finished so far: ${answered} answered. `
      : `${answered} of ${n} answered${answered < n ? ` (${n - answered} didn't)` : ''}. `
    : fin.length < n
      ? `${fin.length} of ${n} finished so far: ${right} right. `
      : `${right} of ${n} got it right. `
  const what = (l: string) => (l === 'answer' ? 'an answer straight away' : l)
  if (topFirst && topN! < n) s += `${topN} of ${n} started with ${what(topFirst)}. `
  else if (topFirst && fin.length === n) s += `All ${n} started with ${what(topFirst)}. `
  const wrong = fin.filter((r) => r.end.passed === false)
  if (wrong.length && fin.length === n) {
    const telling = toolNames.find(
      (t) => wrong.every((r) => !r.moves.some((m) => m.label.includes(t))) && fin.some((r) => r.end.passed && r.moves.some((m) => m.label.includes(t))),
    )
    if (telling) s += `${wrong.length === 1 ? 'The wrong one' : wrong.length === 2 ? 'Both wrong ones' : `All ${wrong.length} wrong ones`} never used ${telling}. `
    else {
      const reasons: Record<string, number> = {}
      wrong.forEach((r) => r.end.reasons.forEach((x) => (reasons[x] = (reasons[x] ?? 0) + 1)))
      const [rs, rn] = Object.entries(reasons).sort((a, b) => b[1] - a[1])[0] ?? []
      if (rs) s += `${rn} of the wrong ones: ${rs}.`
    }
  }
  if (broke.length) s += ` ${broke.length === 1 ? 'One run' : `${broke.length} runs`} broke or ${broke.length === 1 ? 'was' : 'were'} stopped, so ${broke.length === 1 ? 'it isn\'t' : 'they aren\'t'} counted.`
  if (fin.length === n && (checked ? right === n : answered === n)) {
    const paths = new Set(runs.map((r) => r.moves.map((m) => `${m.label}x${m.n}`).join('>'))).size
    s += paths > 1 ? ` They took ${paths} different paths.` : ' Every run took the same path.'
  }
  return s.replace(/\s+/g, ' ').trim()
}
