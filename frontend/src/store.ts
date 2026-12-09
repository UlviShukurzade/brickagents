import { create } from 'zustand'
import type { Connection, Edge, EdgeChangeset, Node, NodeChangeset } from '@xyflow/react'
import { addEdge } from '@xyflow/react'
import { api, type Analysis, type Availability, type Catalog, type ForkSource, type Graph, type KindSpec, type LivePartial, type PortSpec, type Project, type RecordingSet, type SystemInfo } from './api'
import type { RunEvent } from './events'
import { at, prep, type At, type Run, type Seg } from './player'
export type { Run }

export type BrickData = { kind: string; params: Record<string, unknown> }
export type BrickNode = Node<BrickData, 'brick'>
export type Tab = 'build' | 'test' | 'deploy'

type Snapshot = { nodes: BrickNode[]; edges: Edge[] }

export type Player = {
  set: number // which recorded model
  run: number // which run is shown on the canvas
  mode: '1' | '10' // watch one run, or ten side by side
  clock: number // seconds into the recording
  playing: boolean
  speed: number
}

/** One run of a live batch, read from the backend a little at a time. */
export type LiveRun = {
  id: string
  draw: number
  events: RunEvent[]
  partial: LivePartial | null
  status: 'queued' | 'running' | 'waiting' | 'done'
  waiting: string | null
  now: number
}
/** Your design's runs going on now (or just finished): several tries of the same task. */
export type Live = { id: string; offset: number; runs: LiveRun[]; status: 'running' | 'waiting' | 'done' }

type State = {
  system: SystemInfo | null
  catalog: Catalog | null
  kinds: Record<string, KindSpec>
  project: Project | null
  nodes: BrickNode[]
  edges: Edge[]
  analysis: Analysis | null
  tab: Tab
  saving: 'idle' | 'saving' | 'saved' | 'error'
  toast: { msg: string; kind: 'info' | 'error' | 'success' } | null
  past: Snapshot[]
  future: Snapshot[]
  recordings: RecordingSet[] | null
  player: Player
  selTurn: number | null
  source: 'live' | 'recorded' // what the canvas shows: your own run, or the template's recordings
  live: Live | null
  models: Availability | null
  dryRun: boolean
  runCount: number // how many tries each press of Run starts
  pinned: { graph: Graph; at: number } | null // design A, to race against what you change
  raceA: Live | null // A's runs in a race (B's are `live`)

  init: () => Promise<void>
  openProject: (id: string) => Promise<void>
  setTab: (t: Tab) => void
  notify: (msg: string, kind?: 'info' | 'error' | 'success') => void
  onNodesChange: (c: NodeChangeset<BrickNode>) => void
  onEdgesChange: (c: EdgeChangeset<Edge>) => void
  onConnect: (c: Connection) => void
  checkpoint: () => void
  undo: () => void
  redo: () => void
  addBrick: (kind: string, position?: { x: number; y: number }) => string
  updateParams: (id: string, params: Record<string, unknown>) => void
  tidy: () => void
  graph: () => Graph
  setProjectName: (name: string) => void
  setPlayer: (patch: Partial<Player>) => void
  selectTurn: (turn: number | null) => void
  setSource: (source: 'live' | 'recorded') => void
  refreshModels: () => Promise<void>
  runLive: (fresh?: boolean) => Promise<void>
  runFork: (source: ForkSource, turn: number, edits: { index: number; text: string }[], n: number) => Promise<void>
  checksNow: () => Project['checks'] | null
  pinA: () => void
  unpin: () => void
  runRace: () => Promise<void>
  pollLive: () => Promise<void>
  stopLive: () => Promise<void>
  answerLive: (approve: boolean) => Promise<void>
}

let uid = 0
let polling = false
let lastEdit = { id: '', t: 0 }
const newId = (prefix: string) => `${prefix.toLowerCase()}-${Date.now().toString(36).slice(-4)}${(uid++).toString(36)}`

export const freshPlayer: Player = { set: 0, run: 0, mode: '1', clock: 0, playing: false, speed: 4 }

export function toFlow(g: Graph): { nodes: BrickNode[]; edges: Edge[] } {
  return {
    nodes: g.nodes.map((n) => ({ id: n.id, type: 'brick', position: n.position ?? { x: 0, y: 0 }, data: { kind: n.type, params: n.params ?? {} } })),
    edges: g.edges.map((e, i) => ({
      id: e.id ?? `e${i}-${e.source}-${e.target}`,
      source: e.source,
      sourceHandle: e.sourceHandle,
      target: e.target,
      targetHandle: e.targetHandle,
    })),
  }
}

export function fromFlow(nodes: BrickNode[], edges: Edge[]): Graph {
  return {
    nodes: nodes.map((n) => ({
      id: n.id,
      type: n.data.kind,
      params: n.data.params,
      position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
    })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, sourceHandle: e.sourceHandle ?? '', target: e.target, targetHandle: e.targetHandle ?? '' })),
  }
}

export function defaults(spec: KindSpec | undefined): Record<string, unknown> {
  const p: Record<string, unknown> = {}
  spec?.params.forEach((x) => (p[x.name] = x.default))
  return p
}

/** A Router's ways out, from its settings (mirrors bricks.route_names). */
export function routeNames(params: Record<string, unknown>): string[] {
  const names: string[] = []
  for (const line of String(params.routes ?? '').split('\n')) {
    const name = line.split(':')[0].trim()
    if (name && name !== 'otherwise' && !names.includes(name)) names.push(name)
  }
  return names
}

/** A brick's ports, with a Router's ways out added from its settings (mirrors bricks.ports_of). */
export function portsOf(spec: KindSpec | undefined, params: Record<string, unknown>): PortSpec[] {
  if (!spec) return []
  if (spec.dynamic_ports !== 'routes') return spec.ports
  const routes: PortSpec[] = routeNames(params).map((n) => ({ id: `route:${n}`, dir: 'out', kind: 'flow', side: 'bottom', label: n, many: false }))
  return [spec.ports[0], ...routes, ...spec.ports.slice(1)]
}

// the loop laid out as a compass: Task above the Model, tools to its right, Memory to its left, Stop below
const MODEL_GAP = 820
const placeTool = (m: BrickNode, i: number, n: number) => ({ x: m.position.x + 400, y: n === 1 ? m.position.y + 20 : m.position.y - 110 + i * 230 })

export const useStore = create<State>((set, get) => ({
  system: null,
  catalog: null,
  kinds: {},
  project: null,
  nodes: [],
  edges: [],
  analysis: null,
  tab: 'build',
  saving: 'idle',
  toast: null,
  past: [],
  future: [],
  recordings: null,
  player: freshPlayer,
  selTurn: null,
  source: 'recorded',
  live: null,
  models: null,
  dryRun: true,
  runCount: 10,
  pinned: null,
  raceA: null,

  init: async () => {
    const [system, catalog] = await Promise.all([api.system(), api.catalog()])
    const kinds: Record<string, KindSpec> = {}
    catalog.kinds.forEach((k) => (kinds[k.type] = k))
    set({ system, catalog, kinds })
  },

  openProject: async (id) => {
    const project = await api.project(id)
    const { nodes, edges } = toFlow(project.graph)
    set({ project, nodes, edges, analysis: null, past: [], future: [], tab: 'build', recordings: null, player: freshPlayer, selTurn: null, live: null, raceA: null, pinned: null, source: project.template ? 'recorded' : 'live' })
    try {
      localStorage.setItem('brickagents:lastProject', id)
    } catch {
      /* storage unavailable */
    }
    if (project.template) {
      api
        .recordings(project.template)
        .then((recordings) => {
          if (get().project?.id !== id) return
          set({ recordings, player: { ...freshPlayer, playing: recordings.length > 0 } })
        })
        .catch(() => set({ recordings: [] }))
    } else set({ recordings: [] })
  },

  setTab: (tab) => set({ tab }),

  notify: (msg, kind = 'info') => {
    set({ toast: { msg, kind } })
    const current = get().toast
    setTimeout(() => {
      if (get().toast === current) set({ toast: null })
    }, kind === 'error' ? 6000 : 3000)
  },

  onNodesChange: (changes) => {
    if (changes.toArray().some((c) => c.type === 'remove')) get().checkpoint()
    set({ nodes: changes.applyTo(get().nodes) })
  },
  onEdgesChange: (changes) => {
    if (changes.toArray().some((c) => c.type === 'remove')) get().checkpoint()
    set({ edges: changes.applyTo(get().edges) })
  },
  onConnect: (c) => {
    get().checkpoint()
    set({ edges: addEdge({ ...c, id: `e-${newId('w')}` }, get().edges) })
  },

  checkpoint: () => {
    const { nodes, edges, past } = get()
    set({ past: [...past.slice(-60), { nodes, edges }], future: [] })
  },
  undo: () => {
    const { past, future, nodes, edges } = get()
    const prev = past[past.length - 1]
    if (!prev) return
    set({ nodes: prev.nodes, edges: prev.edges, past: past.slice(0, -1), future: [{ nodes, edges }, ...future] })
  },
  redo: () => {
    const { past, future, nodes, edges } = get()
    const next = future[0]
    if (!next) return
    set({ nodes: next.nodes, edges: next.edges, past: [...past, { nodes, edges }], future: future.slice(1) })
  },

  addBrick: (kind, position) => {
    const { nodes, edges, kinds } = get()
    get().checkpoint()
    const id = newId(kind)
    const params = defaults(kinds[kind])
    // clicked in the palette: put it where it belongs around the selected (or first) Model, and wire it up
    const model = nodes.find((n) => n.selected && n.data.kind === 'Model') ?? nodes.find((n) => n.data.kind === 'Model')
    const wires: Edge[] = []
    const wire = (s: string, sh: string, t: string, th: string) => wires.push({ id: `e-${newId('w')}`, source: s, sourceHandle: sh, target: t, targetHandle: th })
    const free = (nid: string, handle: string, dir: 'source' | 'target') =>
      !edges.some((e) => (dir === 'source' ? e.source === nid && e.sourceHandle === handle : e.target === nid && e.targetHandle === handle))
    let pos = position
    if (!pos && model) {
      const m = model.position
      if (kind === 'Tool') {
        const mine = edges.filter((e) => e.source === model.id && e.sourceHandle === 'tools').length
        pos = { x: m.x + 400, y: m.y - 110 + mine * 230 }
        params.name = `tool_${mine + 1}`
        wire(model.id, 'tools', id, 'in')
      } else if (kind === 'Memory') {
        pos = { x: m.x - 300, y: m.y + 140 }
        if (free(model.id, 'memory', 'target')) wire(id, 'out', model.id, 'memory')
      } else if (kind === 'Stop') {
        pos = { x: m.x + 20, y: m.y + 300 }
        if (free(model.id, 'answer', 'source')) wire(model.id, 'answer', id, 'in')
      } else if (kind === 'Task') {
        pos = { x: m.x + 20, y: m.y - 190 }
        wire(id, 'next', model.id, 'in')
      } else if (kind === 'Model') {
        pos = { x: Math.max(...nodes.map((n) => n.position.x)) + 460, y: m.y }
      } else pos = { x: m.x + 20, y: m.y + 320 }
    }
    if (!pos) pos = kind === 'Model' ? { x: 280, y: 190 } : { x: 300, y: Math.max(0, ...nodes.map((n) => n.position.y)) + 200 }
    const node: BrickNode = { id, type: 'brick', position: pos, data: { kind, params }, selected: true }
    set({ nodes: [...nodes.map((n) => ({ ...n, selected: false })), node], edges: [...edges, ...wires] })
    return id
  },

  updateParams: (id, params) => {
    // coalesce rapid edits of the same brick (typing, steppers) into one undo step
    const now = Date.now()
    if (lastEdit.id !== id || now - lastEdit.t > 1000) get().checkpoint()
    lastEdit = { id, t: now }
    set({ nodes: get().nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, params: { ...n.data.params, ...params } } } : n)) })
  },

  tidy: () => {
    get().checkpoint()
    const { nodes, edges } = get()
    const pos: Record<string, { x: number; y: number }> = {}
    const out = (id: string, h: string) => edges.filter((e) => e.source === id && e.sourceHandle === h).map((e) => e.target)
    const into = (id: string, h: string) => edges.filter((e) => e.target === id && e.targetHandle === h).map((e) => e.source)
    const models = nodes.filter((n) => n.data.kind === 'Model').sort((a, b) => a.position.x - b.position.x)
    models.forEach((m, i) => {
      const mx = 280 + i * MODEL_GAP
      pos[m.id] = { x: mx, y: 190 }
      const tools = out(m.id, 'tools')
      tools.forEach((t, j) => (pos[t] ??= placeTool({ ...m, position: pos[m.id] }, j, tools.length)))
      into(m.id, 'memory').forEach((mem) => (pos[mem] ??= { x: mx - 300, y: 330 }))
      into(m.id, 'in').forEach((t) => nodes.find((n) => n.id === t)?.data.kind === 'Task' && (pos[t] ??= { x: mx + 20, y: 0 }))
      let y = 490
      for (const next of out(m.id, 'answer')) {
        if (pos[next]) continue
        pos[next] = { x: mx + 20, y }
        y += 170
      }
    })
    let spare = 0
    set({
      nodes: nodes.map((n) => ({ ...n, position: pos[n.id] ?? { x: 280 + models.length * MODEL_GAP, y: 40 + 170 * spare++ } })),
    })
  },

  graph: () => fromFlow(get().nodes, get().edges),

  setProjectName: (name) => {
    const p = get().project
    if (p) set({ project: { ...p, name } })
  },

  setPlayer: (patch) => set({ player: { ...get().player, ...patch } }),
  setSource: (source) => {
    const live = get().live
    set({
      source,
      selTurn: null,
      player: { ...get().player, clock: source === 'live' ? (live ? 1e9 : 0) : 0, playing: source === 'recorded', mode: source === 'live' ? (live && live.runs.length > 1 ? '10' : '1') : get().player.mode, run: 0 },
    })
  },

  refreshModels: async () => {
    try {
      set({ models: await api.models() })
    } catch {
      /* backend restarting */
    }
  },

  checksNow: () => {
    // the template's check only applies to the task it was written for
    const s = get()
    const task = String(s.nodes.find((n) => n.data.kind === 'Task')?.data.params.task ?? '')
    return s.project?.checks && s.project.checks.task === task ? s.project.checks : null
  },

  runFork: async (source, turn, edits, n) => {
    const s = get()
    if (!s.project) return
    try {
      // a changed situation makes the template's check meaningless (sunny weather makes 'beach' right), so only unchanged forks are checked
      const checks = edits.length ? null : get().checksNow()
      const b = await api.fork({ graph: s.graph(), project_id: s.project.id, source, turn, edits, n, dry_run: s.dryRun, checks })
      set({
        source: 'live',
        raceA: null,
        live: { id: b.id, offset: b.offset, status: 'running', runs: b.runs.map((r) => ({ id: r.id, draw: r.draw, events: [], partial: null, status: 'queued', waiting: null, now: 0 })) },
        player: { ...get().player, clock: 0, playing: true, mode: b.runs.length > 1 ? '10' : '1', run: 0 },
        selTurn: null,
      })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  runLive: async (fresh = false) => {
    const s = get()
    if (!s.project) return
    const checks = get().checksNow()
    try {
      const b = await api.startBatch({ graph: s.graph(), project_id: s.project.id, n: s.runCount, dry_run: s.dryRun, fresh, checks })
      set({
        source: 'live',
        raceA: null,
        live: {
          id: b.id,
          offset: b.offset,
          status: 'running',
          runs: b.runs.map((r) => ({ id: r.id, draw: r.draw, events: [], partial: null, status: 'queued', waiting: null, now: 0 })),
        },
        player: { ...get().player, clock: 0, playing: true, mode: b.runs.length > 1 ? '10' : '1', run: 0 },
        selTurn: null,
      })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  pollLive: async () => {
    if (polling) return
    polling = true
    try {
      for (const key of ['live', 'raceA'] as const) {
        const l = get()[key]
        if (!l || l.status === 'done') continue
        const st = await api.batchState(l.id, l.runs.map((r) => r.events.length))
        const cur = get()[key]
        if (!cur || cur.id !== l.id || cur.runs.some((r, i) => r.events.length !== l.runs[i].events.length)) continue
        set({
          [key]: {
            ...cur,
            status: st.status,
            runs: cur.runs.map((r, i) => {
              const u = st.runs[i]
              if (!u) return r
              return { ...r, events: u.events.length ? [...r.events, ...u.events] : r.events, partial: u.partial, status: u.status, waiting: u.waiting, now: u.now ?? r.now }
            }),
          },
        } as Partial<State>)
      }
    } catch {
      /* try again on the next tick */
    } finally {
      polling = false
    }
  },

  pinA: () => set({ pinned: { graph: get().graph(), at: Date.now() } }),
  unpin: () => set({ pinned: null, raceA: null }),

  runRace: async () => {
    const s = get()
    if (!s.project || !s.pinned) return
    const checks = s.project.checks
    const taskOf = (g: Graph) => String(g.nodes.find((n) => n.type === 'Task')?.params.task ?? '')
    const checkFor = (g: Graph) => (checks && checks.task === taskOf(g) ? checks : null)
    const start = (graph: Graph) => api.startBatch({ graph, project_id: s.project!.id, n: s.runCount, dry_run: s.dryRun, fresh: false, checks: checkFor(graph) })
    try {
      // the same draws for both: where A and B are asked the same thing, they get the same answer
      const [a, b] = await Promise.all([start(s.pinned.graph), start(s.graph())])
      const liveOf = (x: typeof a): Live => ({ id: x.id, offset: x.offset, status: 'running', runs: x.runs.map((r) => ({ id: r.id, draw: r.draw, events: [], partial: null, status: 'queued', waiting: null, now: 0 })) })
      set({ source: 'live', raceA: liveOf(a), live: liveOf(b), player: { ...get().player, clock: 0, playing: true, mode: b.runs.length > 1 ? '10' : '1', run: 0 }, selTurn: null })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  stopLive: async () => {
    const l = get().live
    if (l && l.status !== 'done') await api.stopBatch(l.id).catch(() => {})
  },

  answerLive: async (approve) => {
    const l = get().live
    if (!l) return
    try {
      await api.answerBatch(l.id, approve)
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  selectTurn: (turn) => {
    set({ selTurn: turn })
    if (turn != null) set({ nodes: get().nodes.map((n) => (n.selected ? { ...n, selected: false } : n)) })
  },
}))

// ---------------------------------------------------------------- the player's view of the store
/** Which brick a step belongs to, for recordings made before steps said so. */
export type Fallback = { model: string | null; tools: Record<string, string>; stop: string | null }

export type Frame = {
  title: string
  live: boolean
  treeClock: number // the tree shows everything known so far of a live batch
  runs: Run[]
  run: Run
  now: At
  clock: number
  ten: { states: At[] } | null
  fallback: Fallback
}

function fallbackOf(nodes: BrickNode[], edges: Edge[]): Fallback {
  const task = nodes.find((n) => n.data.kind === 'Task')
  const fed = task && edges.find((e) => e.source === task.id && e.sourceHandle === 'next')?.target
  const model = nodes.find((n) => n.id === fed && n.data.kind === 'Model')?.id ?? nodes.find((n) => n.data.kind === 'Model')?.id ?? null
  const tools: Record<string, string> = {}
  nodes.filter((n) => n.data.kind === 'Tool').forEach((n) => (tools[String(n.data.params.name)] ??= n.id))
  edges
    .filter((e) => e.source === model && e.sourceHandle === 'tools')
    .forEach((e) => {
      const t = nodes.find((n) => n.id === e.target)
      if (t) tools[String(t.data.params.name)] = t.id
    })
  const answer = edges.find((e) => e.source === model && e.sourceHandle === 'answer')?.target
  const stop = nodes.find((n) => n.id === answer && n.data.kind === 'Stop')?.id ?? nodes.find((n) => n.data.kind === 'Stop')?.id ?? null
  return { model, tools, stop }
}

/** The brick a step belongs to. */
export function segBrick(f: Frame, seg: Seg): string | null {
  if (seg.brick) return seg.brick
  if (seg.kind === 'model') return f.fallback.model
  if (seg.kind === 'tool') return f.fallback.tools[seg.call.name] ?? null
  if (seg.kind === 'done') return f.fallback.stop
  return null
}

let memo: { key: unknown[]; frame: Frame | null } = { key: [], frame: null }

/** What the canvas shows right now: a recording, or your own run (one object per moment, so components re-render only when it changes). */
export function selectFrame(s: State): Frame | null {
  const key = [s.source, s.live, s.recordings, s.player.set, s.player.run, s.player.mode, s.player.clock, s.nodes, s.edges]
  if (memo.key.length && key.every((k, i) => k === memo.key[i])) return memo.frame
  let frame: Frame | null = null
  const fallback = fallbackOf(s.nodes, s.edges)
  const clock = s.player.clock
  if (s.source === 'live') {
    if (s.live && s.live.runs.length) {
      const runs = s.live.runs.map((r) => prep(r.events, r.draw, r.status === 'done' ? undefined : { partial: r.partial, now: r.now }))
      const run = runs[Math.min(s.player.run, runs.length - 1)]
      const ten = runs.length > 1 ? { states: runs.map((r) => at(r, r.dur)) } : null
      frame = { title: 'Your design', live: true, treeClock: Infinity, runs, run, now: at(run, clock), clock, ten, fallback }
    }
  } else {
    const rs = s.recordings?.[s.player.set]
    if (rs?.runs.length) {
      const runs = rs.runs.map((r) => prep(r.events, r.draw))
      const run = runs[Math.min(s.player.run, runs.length - 1)]
      frame = { title: rs.name, live: false, treeClock: clock, runs, run, now: at(run, clock), clock, ten: s.player.mode === '10' ? { states: runs.map((r) => at(r, clock)) } : null, fallback }
    }
  }
  memo = { key, frame }
  return frame
}

export const maxDur = (f: Frame | null, mode: '1' | '10') => (!f ? 0 : mode === '10' && !f.live ? Math.max(...f.runs.map((r) => r.dur)) : f.run.dur)

/** A run's dot: right, wrong, or (with no check) answered or not. */
export const dotClass = (r: Run, done: boolean) =>
  !done ? '' : r.end.passed === true ? 'good' : r.end.passed === false ? 'bad' : r.end.stop_reason === 'answered' ? 'answered' : r.end.stop_reason === 'error' ? 'broke' : 'bad'

/** What changed between two designs, in plain words. */
export function designDiff(a: Graph, b: Graph, kinds: Record<string, KindSpec>): string[] {
  const out: string[] = []
  const label = (n: Graph['nodes'][number]) =>
    n.type === 'Tool' ? `the ${n.params.name} tool` : n.type === 'Model' ? `the Model (${n.params.model})` : `the ${kinds[n.type]?.label ?? n.type}`
  const A = new Map(a.nodes.map((n) => [n.id, n]))
  const B = new Map(b.nodes.map((n) => [n.id, n]))
  b.nodes.filter((n) => !A.has(n.id)).forEach((n) => out.push(`added ${label(n)}`))
  a.nodes.filter((n) => !B.has(n.id)).forEach((n) => out.push(`removed ${label(n)}`))
  const long = new Set(['instructions', 'description', 'task', 'inputs', 'reply', 'routes'])
  for (const n of b.nodes) {
    const o = A.get(n.id)
    if (!o) continue
    const keys = new Set([...Object.keys(o.params), ...Object.keys(n.params)])
    for (const k of keys) {
      if (JSON.stringify(o.params[k]) === JSON.stringify(n.params[k])) continue
      const what = kinds[n.type]?.params.find((x) => x.name === k)?.label.toLowerCase() ?? k
      out.push(long.has(k) ? `${label(n)}: ${what} changed` : `${label(n)}: ${what} ${String(o.params[k])} → ${String(n.params[k])}`)
    }
  }
  const wires = (g: Graph) => new Set(g.edges.map((e) => `${e.source}|${e.sourceHandle}|${e.target}|${e.targetHandle}`))
  const wa = wires(a)
  const wb = wires(b)
  if (wa.size !== wb.size || [...wa].some((w) => !wb.has(w))) out.push('the wiring changed')
  return out
}

export const fmtTok = (n: number | null | undefined) => (n == null ? '–' : n.toLocaleString('en-US'))
