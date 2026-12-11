import { create } from 'zustand'
import type { Connection, Edge, EdgeChangeset, Node, NodeChangeset } from '@xyflow/react'
import { addEdge } from '@xyflow/react'
import { api, type Analysis, type Availability, type Catalog, type ForkSource, type Graph, type KindSpec, type LivePartial, type PortSpec, type Project, type RecordingSet, type SuiteState, type SystemInfo, type Test, type TestResult } from './api'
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
  suite: SuiteState | null // the tests running now (or just finished)
  testTry: { test: Test; result: TestResult } | null // a test's tries, opened on the Build tab (the one watched is the player's run)
  focus: { id: string; n: number } | null // a brick to bring into view (n: each ask, even for the same brick)

  init: () => Promise<void>
  openProject: (id: string) => Promise<void>
  setTab: (t: Tab) => void
  showBrick: (id: string) => void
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
  saveTest: (t: Omit<Test, 'id'> & { id?: string }) => Promise<boolean>
  deleteTest: (id: string) => Promise<void>
  runTests: (fresh: boolean, only?: string[]) => Promise<void>
  pollSuite: () => Promise<void>
  stopSuite: () => Promise<void>
  openTry: (test: Test, result: TestResult, runId: string) => Promise<void>
}

let uid = 0
let polling = false
let suitePolling = false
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

/** What a run starts from, as text: a Task's words, or a Conversation's messages one per line (as the runner reads it). */
export function startText(nodes: BrickNode[]): string {
  const n = nodes.find((x) => x.data.kind === 'Task' || x.data.kind === 'Conversation')
  if (!n) return ''
  if (n.data.kind === 'Task') return String(n.data.params.task ?? '')
  return String(n.data.params.messages ?? '')
    .split('\n')
    .map((m) => m.trim())
    .filter(Boolean)
    .join('\n')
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
  suite: null,
  testTry: null,
  focus: null,

  init: async () => {
    const [system, catalog] = await Promise.all([api.system(), api.catalog()])
    const kinds: Record<string, KindSpec> = {}
    catalog.kinds.forEach((k) => (kinds[k.type] = k))
    set({ system, catalog, kinds })
  },

  openProject: async (id) => {
    const project = await api.project(id)
    const { nodes, edges } = toFlow(project.graph)
    set({ project, nodes, edges, analysis: null, past: [], future: [], tab: 'build', recordings: null, player: freshPlayer, selTurn: null, live: null, raceA: null, pinned: null, source: project.template ? 'recorded' : 'live', suite: null, testTry: null })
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
  // the Build tab, with this brick selected (its Inspector says what went wrong there)
  // a test try that was open stays behind: its run and its note were about something else
  showBrick: (id) => {
    const live = get().live
    const fromTest = !!live?.id.startsWith('test-')
    set({
      tab: 'build',
      selTurn: null,
      testTry: null,
      ...(fromTest ? { live: null, player: { ...get().player, clock: 0, playing: false, run: 0 } } : {}),
      focus: { id, n: (get().focus?.n ?? 0) + 1 },
      nodes: get().nodes.map((n) => (n.selected !== (n.id === id) ? { ...n, selected: n.id === id } : n)),
    })
  },

  notify: (msg, kind = 'info') => {
    set({ toast: { msg, kind } })
    const current = get().toast
    setTimeout(() => {
      if (get().toast === current) set({ toast: null })
    }, kind === 'error' ? 6000 : 3000)
  },

  onNodesChange: (changes) => {
    const all = changes.toArray()
    // the dashed frames around specialists are drawn from the bricks, not stored: their own size changes change nothing
    if (all.every((c) => 'id' in c && String(c.id).startsWith('frame-'))) return
    if (all.some((c) => c.type === 'remove')) get().checkpoint()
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
    // clicked in the palette: put it where it belongs around the selected (or first) Model, and wire it up.
    // With a Specialist selected, a Tool or another Specialist goes to it instead: it becomes its own.
    const toolish = kind === 'Tool' || kind === 'Specialist'
    const picked = nodes.find((n) => n.selected && (n.data.kind === 'Model' || (toolish && n.data.kind === 'Specialist')))
    const model = picked ?? nodes.find((n) => n.data.kind === 'Model')
    const wires: Edge[] = []
    const wire = (s: string, sh: string, t: string, th: string) => wires.push({ id: `e-${newId('w')}`, source: s, sourceHandle: sh, target: t, targetHandle: th })
    const drop: string[] = [] // wires the new brick replaces
    const moved: Record<string, number> = {} // bricks pushed down to make room
    const free = (nid: string, handle: string, dir: 'source' | 'target') =>
      !edges.some((e) => (dir === 'source' ? e.source === nid && e.sourceHandle === handle : e.target === nid && e.targetHandle === handle))
    let pos = position
    if (!pos && model) {
      const m = model.position
      if (kind === 'Tool' || kind === 'Specialist') {
        // both sit to the right of the model, one under another, wired to its tools port
        const mine = edges.filter((e) => e.source === model.id && e.sourceHandle === 'tools').length
        // around a Model they fan out above and below it; a Specialist's own go down from its top, clear of its neighbours
        pos = model.data.kind === 'Specialist' ? { x: m.x + 400, y: m.y + mine * 250 } : { x: m.x + 400, y: m.y - 110 + mine * 230 }
        const taken = new Set(nodes.map((n) => String(n.data.params.name ?? '')))
        const base = kind === 'Tool' ? 'tool' : 'expert'
        let k = mine + 1
        while (taken.has(`${base}_${k}`)) k++
        params.name = `${base}_${k}`
        wire(model.id, 'tools', id, kind === 'Tool' ? 'in' : 'asked')
      } else if (kind === 'Memory') {
        pos = { x: m.x - 300, y: m.y + 140 }
        if (free(model.id, 'memory', 'target')) wire(id, 'out', model.id, 'memory')
      } else if (kind === 'Stop') {
        pos = { x: m.x + 20, y: m.y + 360 }
        if (free(model.id, 'answer', 'source')) wire(model.id, 'answer', id, 'in')
      } else if (kind === 'Task' || kind === 'Conversation') {
        pos = { x: m.x + 20, y: m.y - 190 }
        wire(id, 'next', model.id, 'in')
      } else if (kind === 'Documents') {
        pos = { x: m.x - 300, y: m.y - 40 }
        if (free(model.id, 'knowledge', 'target')) wire(id, 'out', model.id, 'knowledge')
      } else if (kind === 'Check') {
        // between the model and wherever its answer went: the answer is checked first, a failure goes back to it
        const was = edges.find((e) => e.source === model.id && e.sourceHandle === 'answer')
        pos = { x: m.x + 20, y: m.y + 270 }
        if (was) {
          drop.push(was.id)
          wire(id, 'pass', was.target, was.targetHandle ?? 'in')
          moved[was.target] = 190
        }
        wire(model.id, 'answer', id, 'in')
        wire(id, 'retry', model.id, 'in')
      } else if (kind === 'Model') {
        pos = { x: Math.max(...nodes.map((n) => n.position.x)) + 460, y: m.y }
      } else pos = { x: m.x + 20, y: m.y + 320 }
    }
    if (!pos) pos = kind === 'Model' ? { x: 280, y: 190 } : { x: 300, y: Math.max(0, ...nodes.map((n) => n.position.y)) + 200 }
    const node: BrickNode = { id, type: 'brick', position: pos, data: { kind, params }, selected: true }
    set({
      nodes: [...nodes.map((n) => ({ ...n, selected: false, position: moved[n.id] ? { ...n.position, y: n.position.y + moved[n.id] } : n.position })), node],
      edges: [...edges.filter((e) => !drop.includes(e.id)), ...wires],
    })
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
    const kindOf = (id: string) => nodes.find((n) => n.id === id)?.data.kind
    // how many specialists deep it goes (its frame needs room for the frames inside it)
    const depthOf = (id: string, path: string[] = []): number =>
      kindOf(id) !== 'Specialist' ? 0 : 1 + Math.max(0, ...out(id, 'tools').filter((k) => !path.includes(k)).map((k) => depthOf(k, [...path, id])))
    // a tool takes one row; a specialist takes the rows of its own tools, in a column to its right, plus room for its frame
    const placed = new Set<string>()
    const lay = (id: string, x: number, y: number): number => {
      placed.add(id)
      if (kindOf(id) !== 'Specialist') {
        pos[id] ??= { x, y }
        return 230
      }
      const d = depthOf(id)
      const top = 52 + (d - 1) * 44
      pos[id] ??= { x, y: y + top }
      let h = 0
      for (const k of out(id, 'tools')) if (!placed.has(k)) h += lay(k, x + 400, y + top + h)
      return top + Math.max(300, h) + 22 + (d - 1) * 22 + 20
    }
    // what comes before the Models: a Router, a Check or a Human check between the Task and a Model gets a row of its own above them
    const between = ['Router', 'Check', 'HumanCheck']
    const starts = nodes.filter((n) => ['Task', 'Conversation'].includes(n.data.kind)).map((n) => n.id)
    const head = new Set<string>()
    const ends: string[] = [] // their ways out that aren't a Model, like a Stop
    const back = new Set<string>() // wires that go back up
    const order: string[] = [] // each brick after the ones it leads to
    const seen: Record<string, 'open' | 'done'> = {}
    const visit = (id: string) => {
      seen[id] = 'open'
      for (const e of edges.filter((w) => w.source === id)) {
        const k = kindOf(e.target) ?? ''
        if (k === 'Model') continue
        if (!between.includes(k)) {
          if (!ends.includes(e.target)) ends.push(e.target)
        } else if (seen[e.target] === 'open') back.add(e.id)
        else if (!seen[e.target]) {
          head.add(e.target)
          visit(e.target)
        }
      }
      seen[id] = 'done'
      order.push(id)
    }
    starts.forEach((s) => seen[s] || visit(s))
    const depth: Record<string, number> = {}
    for (const id of [...order].reverse())
      for (const e of edges) if (e.source === id && head.has(e.target) && !back.has(e.id)) depth[e.target] = Math.max(depth[e.target] ?? 0, (depth[id] ?? 0) + 1)
    const rows = Math.max(0, ...Object.values(depth))
    // the ways on, without the ones that go back or aside
    const ahead = (id: string) => [...new Set(edges.filter((e) => e.source === id && !back.has(e.id) && e.sourceHandle !== 'retry' && e.sourceHandle !== 'reject').map((e) => e.target))]
    // a brick that splits the run sits between the columns it leads to, so the Models come down far enough to clear their tools
    const split = order.some((id) => ahead(id).length > 1)
    const my = rows ? 190 + 170 * rows + (split ? 120 : 0) : 190
    const dy = my - 190

    // what follows a brick goes right under it; what follows a Check, a Router or a Human check too (a way back to a model doesn't)
    const stack = (from: string[], x: number, y: number) => {
      const below = [...from]
      while (below.length) {
        const next = below.shift()!
        if (pos[next] || kindOf(next) === 'Model' || head.has(next)) continue
        pos[next] = { x, y }
        y += 170
        const after = edges.filter((e) => e.source === next && e.sourceHandle !== 'retry').map((e) => e.target)
        if (between.includes(kindOf(next) ?? '')) below.unshift(...after)
      }
    }
    let column = 280
    models.forEach((m) => {
      const mx = column
      pos[m.id] = { x: mx, y: my }
      const tools = out(m.id, 'tools')
      let ty = (tools.length === 1 ? 210 : 80) + dy
      for (const t of tools) if (!pos[t]) ty += lay(t, mx + 400, ty)
      // the next Model goes right of everything this one reaches (specialists' tools sit further out)
      column = Math.max(mx + MODEL_GAP, ...Object.values(pos).map((q) => q.x + 420))
      into(m.id, 'memory').forEach((mem) => (pos[mem] ??= { x: mx - 300, y: 330 + dy }))
      into(m.id, 'knowledge').forEach((d) => (pos[d] ??= { x: mx - 300, y: 140 + dy }))
      stack(out(m.id, 'answer'), mx + 20, 550 + dy) // below the Model, with room for the pile it grows during a run
    })
    // a way out that no Model leads to, like a Router's 'otherwise' to a Stop, gets a column of its own on the Models' row
    for (const end of ends) {
      if (pos[end]) continue
      const x = models.length ? Math.max(...Object.values(pos).map((q) => q.x + 420)) : 300
      stack([end], x, my)
      column = Math.max(column, x + 420)
    }
    // then each brick before the Models goes over the middle of what it leads to, and the Task over that
    const xs: Record<string, number> = {}
    for (const id of order) {
      const under = ahead(id)
        .map((k) => (kindOf(k) === 'Model' ? (pos[k] ? pos[k].x + 20 : undefined) : head.has(k) ? xs[k] : pos[k]?.x))
        .filter((v): v is number => v !== undefined)
      if (under.length) xs[id] = (Math.min(...under) + Math.max(...under)) / 2
    }
    for (const id of [...order].reverse()) for (const k of ahead(id)) if (head.has(k)) xs[k] ??= xs[id]
    const first = models.length ? pos[models[0].id].x + 20 : 300
    for (const id of order) pos[id] ??= { x: xs[id] ?? first, y: head.has(id) ? 190 + 170 * (depth[id] - 1) : 0 }
    let spare = 0
    set({
      nodes: nodes.map((n) => ({ ...n, position: pos[n.id] ?? { x: column, y: 40 + 170 * spare++ } })),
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
      testTry: source === 'live' ? get().testTry : null,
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
    const task = startText(s.nodes)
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
        testTry: null,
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
        testTry: null,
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
    const taskOf = (g: Graph) => startText(toFlow(g).nodes)
    const checkFor = (g: Graph) => (checks && checks.task === taskOf(g) ? checks : null)
    const start = (graph: Graph) => api.startBatch({ graph, project_id: s.project!.id, n: s.runCount, dry_run: s.dryRun, fresh: false, checks: checkFor(graph) })
    try {
      // the same draws for both: where A and B are asked the same thing, they get the same answer
      const [a, b] = await Promise.all([start(s.pinned.graph), start(s.graph())])
      const liveOf = (x: typeof a): Live => ({ id: x.id, offset: x.offset, status: 'running', runs: x.runs.map((r) => ({ id: r.id, draw: r.draw, events: [], partial: null, status: 'queued', waiting: null, now: 0 })) })
      set({ source: 'live', raceA: liveOf(a), live: liveOf(b), player: { ...get().player, clock: 0, playing: true, mode: b.runs.length > 1 ? '10' : '1', run: 0 }, selTurn: null, testTry: null })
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
  // ---------------------------------------------------------------- tests (the Test tab)
  saveTest: async (t) => {
    const p = get().project
    if (!p) return false
    try {
      const saved = t.id ? await api.editTest(p.id, t as Test) : await api.addTest(p.id, t)
      const tests = p.tests ?? []
      const old = tests.find((x) => x.id === t.id)
      // its old results were for the old task or checks; a new name keeps them (the backend does the same)
      const changed = !!old && (old.task !== saved.task || JSON.stringify(old.checks) !== JSON.stringify(saved.checks))
      const results = { ...(p.results ?? {}) }
      if (changed) delete results[saved.id]
      const suite = get().suite
      set({
        project: { ...p, tests: t.id ? tests.map((x) => (x.id === t.id ? saved : x)) : [...tests, saved], results },
        suite: suite && changed ? { ...suite, tests: suite.tests.filter((r) => r.test !== saved.id) } : suite,
      })
      return true
    } catch (e) {
      get().notify((e as Error).message, 'error')
      return false
    }
  },

  deleteTest: async (id) => {
    const p = get().project
    if (!p) return
    try {
      await api.deleteTest(p.id, id)
      const results = { ...(p.results ?? {}) }
      delete results[id]
      const suite = get().suite
      set({ project: { ...p, tests: (p.tests ?? []).filter((t) => t.id !== id), results }, suite: suite && { ...suite, tests: suite.tests.filter((r) => r.test !== id) } })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  runTests: async (fresh, only) => {
    const s = get()
    if (!s.project) return
    try {
      set({ suite: await api.runTests(s.project.id, { graph: s.graph(), n: 10, dry_run: s.dryRun, fresh, only }) })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  pollSuite: async () => {
    const cur = get().suite
    if (!cur || cur.status === 'done' || suitePolling) return
    suitePolling = true
    try {
      const st = await api.suite(cur.id)
      if (get().suite?.id !== cur.id) return
      set({ suite: st })
      const p = get().project
      // a stopped run keeps nothing: the results from before stay
      if (st.status === 'done' && !st.stopped && p) set({ project: { ...p, results: { ...(p.results ?? {}), ...Object.fromEntries(st.tests.map((t) => [t.test, t])) } } })
    } catch (e) {
      if (String((e as Error).message).includes('No such test run')) {
        // the backend restarted: that run is gone (a run that hadn't finished saved nothing)
        set({ suite: null })
        get().notify('That test run ended when the app restarted. Run the tests again.', 'info')
      } // anything else: the backend is restarting, try again on the next tick
    } finally {
      suitePolling = false
    }
  },

  stopSuite: async () => {
    const cur = get().suite
    if (!cur) return
    try {
      await api.stopSuite(cur.id)
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },

  openTry: async (test, result, runId) => {
    // the test's finished tries go under the canvas; the one you clicked opens at the turn where it went wrong
    try {
      const done = result.runs.filter((r) => r.status === 'done')
      const states = await Promise.all(done.map((r) => api.runState(r.run_id, 0)))
      const runs: LiveRun[] = states.map((st) => ({ id: st.id, draw: st.draw, events: st.events, partial: null, status: 'done', waiting: null, now: st.now ?? 0 }))
      const i = Math.max(0, runs.findIndex((r) => r.id === runId))
      const pick = done[i]
      const run = prep(runs[i].events, runs[i].draw)
      const seg = run.segs.find((g) => g.kind === 'model' && g.turn === pick.turn) ?? run.segs.find((g) => g.turn === pick.turn)
      set({
        tab: 'build',
        source: 'live',
        raceA: null,
        live: { id: `test-${test.id}`, offset: 0, status: 'done', runs },
        player: { ...get().player, run: i, mode: runs.length > 1 ? '10' : '1', clock: seg ? Math.max(seg.start, seg.end - 0.05) : run.dur + 3, playing: false },
        selTurn: pick.turn,
        nodes: get().nodes.map((n) => (n.selected ? { ...n, selected: false } : n)),
        testTry: { test, result: { ...result, runs: done } },
      })
    } catch (e) {
      get().notify((e as Error).message, 'error')
    }
  },
}))

// ---------------------------------------------------------------- the player's view of the store
/** What people call a brick: a tool or specialist by its name, a Model by its model, anything else by its kind. */
export function brickName(nodes: BrickNode[], kinds: Record<string, KindSpec>, id: string): string | null {
  const n = nodes.find((x) => x.id === id)
  if (!n) return null
  const p = n.data.params
  if ((n.data.kind === 'Tool' || n.data.kind === 'Specialist') && p.name) return String(p.name)
  const label = `the ${kinds[n.data.kind]?.label ?? n.data.kind}`
  if (nodes.filter((x) => x.data.kind === n.data.kind).length === 1) return label
  // several of a kind: a Model by its model, anything else by where it sits from the left
  if (n.data.kind === 'Model' && p.model && nodes.filter((x) => x.data.kind === 'Model' && x.data.params.model === p.model).length === 1) return `${label} (${String(p.model)})`
  const order = nodes.filter((x) => x.data.kind === n.data.kind).sort((a, b) => a.position.x - b.position.x || a.position.y - b.position.y)
  return `${label} (${['first', 'second', 'third', 'fourth', 'fifth'][order.indexOf(n)] ?? `#${order.indexOf(n) + 1}`})`
}

/** Which brick a step belongs to, for recordings made before steps said so. */
export type Fallback = { model: string | null; tools: Record<string, string>; stop: string | null; start: string | null }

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
  const task = nodes.find((n) => n.data.kind === 'Task' || n.data.kind === 'Conversation')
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
  return { model, tools, stop, start: task?.id ?? null }
}

/** The brick a step belongs to. */
export function segBrick(f: Frame, seg: Seg): string | null {
  if (seg.brick) return seg.brick
  if (seg.kind === 'model') return f.fallback.model
  if (seg.kind === 'tool') return f.fallback.tools[seg.call.name] ?? null
  if (seg.kind === 'done') return f.fallback.stop
  if (seg.kind === 'said') return f.fallback.start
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

/** Every model that can run in the design (Models, and Specialists something asks), one per line: "kind, name, provider, model".
 * A plain string, for selectors. */
export const modelsKey = (s: { nodes: BrickNode[]; edges: Edge[] }) =>
  s.nodes
    .filter(
      (n) =>
        n.data.kind === 'Model' ||
        (n.data.kind === 'Specialist' && s.edges.some((e) => e.target === n.id && e.targetHandle === 'asked')) ||
        (n.data.kind === 'Router' && n.data.params.decides === 'a model') ||
        (n.data.kind === 'Check' && n.data.params.checks === 'a model'),
    )
    .map((n) => [n.data.kind, String(n.data.params.name ?? ''), String(n.data.params.provider ?? 'lmstudio'), String(n.data.params.model ?? '')].join('\t'))
    .join('\n')

const PAID = ['openai', 'anthropic']

/** Does any model in the design (from modelsKey) run on a paid service? */
export const anyPaid = (key: string) => key.split('\n').some((l) => PAID.includes(l.split('\t')[2]))

/** Why the design's models can't run here, in plain words, or null. Every model counts, specialists too:
 * a place that isn't running, a model LM Studio doesn't have, or runs that cost money without a yes. */
export function modelProblem(key: string, models: Availability | null, paidOk: boolean, runs: number): string | null {
  const all = key
    ? key.split('\n').map((l) => {
        const [kind, name, provider, model] = l.split('\t')
        return { kind, name, provider, model }
      })
    : []
  for (const m of all) {
    const where = models?.[m.provider]
    if (where && !where.ok) return where.help ?? `${m.provider} isn't reachable.`
    if (where?.ok && m.provider === 'lmstudio' && where.models.length && !where.models.includes(m.model))
      return `LM Studio doesn't have ${m.model}. In ${m.kind === 'Specialist' ? `the specialist ${m.name}` : m.kind === 'Router' ? 'the Router' : m.kind === 'Check' ? 'the Check' : 'the Model brick'}, pick one it has: ${where.models.join(', ')}.`
  }
  const paid = [...new Set(all.filter((m) => PAID.includes(m.provider)).map((m) => m.provider))]
  if (paid.length && !paidOk) return `Runs on ${paid.join(' and ')} cost money: ${runs} runs make about ${runs * 3} model calls. Tick the box to go ahead.`
  return null
}

/** What changed between two designs, in plain words. */
export function designDiff(a: Graph, b: Graph, kinds: Record<string, KindSpec>): string[] {
  const out: string[] = []
  const label = (n: Graph['nodes'][number]) =>
    n.type === 'Tool'
      ? `the ${n.params.name} tool`
      : n.type === 'Specialist'
        ? `the specialist ${n.params.name}`
        : n.type === 'Model'
          ? `the Model (${n.params.model})`
          : `the ${kinds[n.type]?.label ?? n.type}`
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
