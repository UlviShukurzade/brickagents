// The player: turns a run's events into what the canvas shows at any moment.
// A run becomes a list of segments on a timeline: each model turn lasts as long as it really took,
// each tool step is held a little so you can see it, and the end is a single point.

import type { ModelCallFinished, PartKind, RunEvent, RunFinished, Sent, ToolCalled } from './events'

export const TOOL_HOLD = 1.4 // seconds a tool step stays on screen (tools themselves answer instantly)

export type Seg =
  | { kind: 'model'; turn: number; start: number; end: number; sent: Sent; fin: ModelCallFinished }
  | { kind: 'tool'; turn: number; start: number; end: number; call: ToolCalled }
  | { kind: 'error'; turn: number; start: number; end: number; message: string }
  | { kind: 'done'; turn: number; start: number; end: number; fin: RunFinished }

export type ModelSeg = Extract<Seg, { kind: 'model' }>
export type Move = { label: string; n: number; t: number }

export type Run = {
  draw: number
  segs: Seg[]
  dur: number
  end: RunFinished
  moves: Move[]
  tools: string[]
  limit: number
  maxTurns: number
}

const cache = new WeakMap<RunEvent[], Run>()

export function prep(events: RunEvent[], draw: number): Run {
  const hit = cache.get(events)
  if (hit) return hit
  const segs: Seg[] = []
  let t = 0
  let sent: Sent | null = null
  let end: RunFinished | null = null
  let tools: string[] = []
  let limit = 8192
  let maxTurns = 8
  for (const e of events) {
    if (e.type === 'run_started') {
      tools = e.tools
      limit = e.context
      maxTurns = e.max_turns
    } else if (e.type === 'sent') sent = e
    else if (e.type === 'model_call_finished' && sent) {
      const d = Math.max(0.8, e.latency_ms / 1000)
      segs.push({ kind: 'model', turn: e.turn, start: t, end: t + d, sent, fin: e })
      t += d
    } else if (e.type === 'tool_called') {
      segs.push({ kind: 'tool', turn: e.turn, start: t, end: t + TOOL_HOLD, call: e })
      t += TOOL_HOLD
    } else if (e.type === 'error') {
      segs.push({ kind: 'error', turn: e.turn ?? 0, start: t, end: t + 0.6, message: e.message })
      t += 0.6
    } else if (e.type === 'run_finished') {
      end = e
      segs.push({ kind: 'done', turn: e.turns, start: t, end: t + 0.01, fin: e })
    }
  }
  if (!end) {
    end = { seq: 0, t, type: 'run_finished', stop_reason: 'error', answer: null, passed: false, reasons: ['the recording is cut short'], turns: 0, seconds: t }
    segs.push({ kind: 'done', turn: 0, start: t, end: t + 0.01, fin: end })
  }
  const run: Run = { draw, segs, dur: t, end, moves: [], tools, limit, maxTurns }
  run.moves = movesOf(run)
  cache.set(events, run)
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

/** Where a run stands at time c. */
export function at(run: Run, c: number) {
  const done = c >= run.dur
  const active = done ? run.segs[run.segs.length - 1] : (run.segs.find((s) => c >= s.start && c < s.end) ?? run.segs[0])
  const past = run.segs.filter((s) => s.end <= c)
  const lastModel = [...run.segs].reverse().find((s): s is ModelSeg => s.kind === 'model' && s.start <= c) ?? null
  return { done, active, past, lastModel, turn: lastModel?.turn ?? 0 }
}
export type At = ReturnType<typeof at>

// ---------------------------------------------------------------- what the model was sent
export const PART: Record<PartKind, { color: string; label: string; hatch?: boolean }> = {
  instructions: { color: '#f4834a', label: 'Instructions' },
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
export const historyParts = (parts: ScaledPart[]) => parts.filter((p) => p.kind !== 'instructions' && p.kind !== 'tools')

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
  e.stop_reason === 'answered' ? `it answered (turn ${e.turns})` : e.stop_reason === 'turn_limit' ? 'it hit the turn limit' : 'something went wrong'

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

export function treeOf(runs: Run[], c: number): TreeNode {
  const root: TreeNode = { label: 'start', depth: 0, runs: [], ns: [], children: [] }
  runs.forEach((r, i) => {
    let node = root
    node.runs.push(i)
    for (const m of r.moves.filter((m) => m.t <= c)) {
      let ch = node.children.find((x) => x.label === m.label)
      if (!ch) {
        ch = { label: m.label, depth: node.depth + 1, runs: [], ns: [], children: [] }
        node.children.push(ch)
      }
      ch.runs.push(i)
      ch.ns.push(m.n)
      node = ch
    }
    if (c >= r.dur) (node.ends ||= []).push(i)
  })
  return root
}

/** One or two plain sentences about ten runs so far. */
export function summarySentence(runs: Run[], c: number, toolNames: string[]): string {
  const fin = runs.filter((r) => c >= r.dur)
  const n = runs.length
  if (!fin.length) {
    const started = runs.filter((r) => r.moves.some((m) => m.t <= c)).length
    return started
      ? `${n} runs of the same task, side by side. ${started} have made their first move.`
      : `${n} runs of the same task, with the same instructions and tools.`
  }
  const right = fin.filter((r) => r.end.passed).length
  const firsts: Record<string, number> = {}
  runs.forEach((r) => {
    const m = r.moves[0]
    if (m && m.t <= c) firsts[m.label] = (firsts[m.label] ?? 0) + 1
  })
  const [topFirst, topN] = Object.entries(firsts).sort((a, b) => b[1] - a[1])[0] ?? []
  let s = fin.length < n ? `${fin.length} of ${n} finished so far: ${right} right. ` : `${right} of ${n} got it right. `
  const what = (l: string) => (l === 'answer' ? 'an answer straight away' : l)
  if (topFirst && topN! < n) s += `${topN} of ${n} started with ${what(topFirst)}. `
  else if (topFirst && fin.length === n) s += `All ${n} started with ${what(topFirst)}. `
  const wrong = fin.filter((r) => !r.end.passed)
  if (wrong.length && fin.length === n) {
    const telling = toolNames.find(
      (t) => wrong.every((r) => !r.moves.some((m) => m.label.includes(t))) && fin.some((r) => r.end.passed && r.moves.some((m) => m.label.includes(t))),
    )
    if (telling) s += `${wrong.length === 1 ? 'The wrong one' : `All ${wrong.length} wrong ones`} never used ${telling}.`
    else {
      const reasons: Record<string, number> = {}
      wrong.forEach((r) => r.end.reasons.forEach((x) => (reasons[x] = (reasons[x] ?? 0) + 1)))
      const [rs, rn] = Object.entries(reasons).sort((a, b) => b[1] - a[1])[0] ?? []
      if (rs) s += `${rn} of the wrong ones: ${rs}.`
    }
  }
  if (fin.length === n && right === n) {
    const paths = new Set(runs.map((r) => r.moves.map((m) => `${m.label}x${m.n}`).join('>'))).size
    s += paths > 1 ? ` They took ${paths} different paths to get there.` : ' Every run took the same path.'
  }
  return s.replace(/\s+/g, ' ').trim()
}
