// Typed client for the Brick Agents backend.
import type { Part, RunEvent } from './events'

export type ParamSpec = {
  name: string
  kind: 'text' | 'longtext' | 'int' | 'float' | 'bool' | 'choice'
  default: unknown
  label: string
  help: string
  choices: string[] | null
  min: number | null
  max: number | null
  show_if: Record<string, string[]> | null
}

export type PortSpec = {
  id: string
  dir: 'in' | 'out'
  kind: 'flow' | 'tools' | 'memory'
  side: 'top' | 'bottom' | 'left' | 'right'
  label: string
  many: boolean
}

export type KindSpec = {
  type: string
  label: string
  color: string
  description: string
  params: ParamSpec[]
  ports: PortSpec[]
  dynamic_ports: 'routes' | null
  singleton: boolean
}

export type Catalog = { kinds: KindSpec[] }

export type GraphNode = { id: string; type: string; params: Record<string, unknown>; position: { x: number; y: number } }
export type GraphEdge = { id?: string; source: string; sourceHandle: string; target: string; targetHandle: string }
export type Graph = { nodes: GraphNode[]; edges: GraphEdge[] }

export type NodeReport = { error: string | null; warning: string | null }
// design: a fingerprint of the design (bricks, settings, wires; not where they sit), to tell whether test results are for it
export type Analysis = { ok: boolean; issues: string[]; nodes: Record<string, NodeReport>; edges_bad: string[]; design?: string }

export type Checks = { task: string; expect: Record<string, string[]>; words: string }
export type Template = { id: string; name: string; subtitle: string; description: string; graph: Graph; recorded: string[]; checks: Checks }

export type Project = {
  id: string
  name: string
  template: string | null
  graph: Graph
  checks?: Checks
  tests?: Test[]
  results?: Record<string, TestResult>
  created?: number
  updated?: number
}

/** A test: a task, and what a right run looks like. Only the checks that say something are kept. */
export type TestChecks = { contains_any?: string[]; exact?: string; must_call?: string[]; must_not_call?: string[]; max_turns?: number | null }
export type Test = { id: string; name: string; task: string; checks: TestChecks; created?: number }
export type FailGroup = 'broke' | 'looped' | 'limit' | 'wrong_tool' | 'bad_input' | 'no_tool' | 'wrong_answer'
/** One try of a test: passed is null while it runs, and when it broke or was stopped.
 * turn and brick: where it went wrong (brick is missing in results saved before tries said so). */
export type TestTry = {
  run_id: string
  draw: number
  status: 'queued' | 'running' | 'waiting' | 'done'
  passed: boolean | null
  group: FailGroup | null
  turn: number | null
  brick?: string | null
  why: string
}
export type TestResult = {
  test: string
  design: string
  at: number
  runs: TestTry[]
  passed: number
  judged: number
  flaky: boolean
  groups: { group: FailGroup; label: string; count: number }[]
}
export type SuiteState = { id: string; status: 'running' | 'done'; stopped?: boolean; design: string; tests: TestResult[] }
export type ProjectSummary = { id: string; name: string; updated: number; template: string | null }

export type RecordedRun = { draw: number; events: RunEvent[] }
export type RecordingSet = {
  id: string
  name: string
  where: string
  model: string
  provider: string
  recorded_at: string
  runs: RecordedRun[]
}

export type SystemInfo = { name: string; version: string }

export type Availability = Record<string, { ok: boolean; models: string[]; help?: string }>
export type LivePartial = { brick: string | null; turn: number; text: string; thinking: string }
export type RunState = { id: string; status: 'queued' | 'running' | 'waiting' | 'done'; waiting: string | null; draw: number; events: RunEvent[]; partial: LivePartial | null; now: number | null }
export type ForkSource = { run_id: string } | { template: string; set: string; draw: number }
export type TurnMessage = { index: number; role: 'user' | 'assistant' | 'tool'; label: string; text: string; calls: string[] }
export type Change = { kind: 'sentence' | 'tool_description' | 'tool' | 'message'; index?: number; tool?: string; text?: string }
export type Move = { draw: number; move: string; text: string; thinking: string; cached: boolean }
export type Verdict = { p: number; words: string; level: 'clear' | 'maybe' | 'none'; control: number; changed: number }
export type WhyResult = { turn: number; choice: string; change: Change; change_words: string; n: number; control: Move[]; changed: Move[]; verdict: Verdict | null; reason: string | null }
export type SweepRow = { index: number; sentence: string; changed: number; control: number; moves: string[]; p: number; words: string; level: string }
export type SweepResult = { turn: number; choice: string; n: number; control: number | null; rows: SweepRow[] }
/** A Router, Check or Human check a run passes before its first Model, and what it decided. */
export type PathStep = { brick: string; type: 'Router' | 'Check' | 'HumanCheck'; by?: 'rule' | 'model'; route?: string; passed?: boolean; reason?: string; approved?: boolean }
/** Before any run: what the first model is sent on its first turn (every_turn: the part it's sent again every turn).
 * path: what the run passes on the way to it. brick is null when a model decides the way first (waits names that brick). */
export type Preview = { brick: string | null; parts: Part[]; est_tokens: number; limit: number; every_turn: number; tools: string[]; provider?: string; path?: PathStep[]; waits?: string | null }
/** by_brick: the first moves of each Model reached ('' for tries that ended before any); picks: what the deciding model chose. */
export type FirstResult = {
  preview: Preview
  n: number
  counts: Record<string, number>
  moves: { draw: number; move: string; text: string; brick: string | null }[]
  by_brick?: Record<string, Record<string, number>>
  picks?: Record<string, number>
  previews?: Record<string, Preview>
}
export type ExperimentState = { id: string; kind: 'why' | 'sweep' | 'first'; status: 'running' | 'done' | 'error'; done: number; total: number; error: string | null; result: WhyResult & SweepResult }
export type BatchState = { id: string; status: 'running' | 'waiting' | 'done'; offset: number; runs: RunState[] }

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* not JSON */
    }
    throw new Error(msg)
  }
  return (res.headers.get('content-type') ?? '').includes('json') ? res.json() : ((await res.text()) as T)
}

export const api = {
  system: () => req<SystemInfo>('GET', '/api/system'),
  catalog: () => req<Catalog>('GET', '/api/catalog'),
  templates: () => req<Template[]>('GET', '/api/templates'),
  recordings: (template: string) => req<RecordingSet[]>('GET', `/api/templates/${template}/recordings`),
  analyze: (graph: Graph) => req<Analysis>('POST', '/api/analyze', graph),
  projects: () => req<ProjectSummary[]>('GET', '/api/projects'),
  project: (id: string) => req<Project>('GET', `/api/projects/${id}`),
  createProject: (body: { template?: string; name?: string; graph?: Graph }) => req<Project>('POST', '/api/projects', body),
  saveProject: (p: Pick<Project, 'id' | 'name' | 'graph'>) => req<Project>('PUT', `/api/projects/${p.id}`, p),
  deleteProject: (id: string) => req<{ ok: boolean }>('DELETE', `/api/projects/${id}`),
  addTest: (pid: string, t: Omit<Test, 'id'>) => req<Test>('POST', `/api/projects/${pid}/tests`, t),
  editTest: (pid: string, t: Test) => req<Test>('PUT', `/api/projects/${pid}/tests/${t.id}`, t),
  deleteTest: (pid: string, tid: string) => req<{ ok: boolean }>('DELETE', `/api/projects/${pid}/tests/${tid}`),
  runTests: (pid: string, body: { graph: Graph; n: number; dry_run: boolean; fresh: boolean; only?: string[] }) =>
    req<SuiteState>('POST', `/api/projects/${pid}/tests/run`, body),
  suite: (id: string) => req<SuiteState>('GET', `/api/suites/${id}`),
  stopSuite: (id: string) => req<{ ok: boolean }>('POST', `/api/suites/${id}/stop`),
  models: () => req<Availability>('GET', '/api/models'),
  startRun: (body: { graph: Graph; project_id?: string; dry_run: boolean }) => req<{ id: string; draw: number }>('POST', '/api/runs', body),
  runState: (id: string, since: number) => req<RunState>('GET', `/api/runs/${id}?since=${since}`),
  stopRun: (id: string) => req<{ ok: boolean }>('POST', `/api/runs/${id}/stop`),
  answerRun: (id: string, approve: boolean) => req<{ ok: boolean }>('POST', `/api/runs/${id}/answer`, { approve }),
  startBatch: (body: { graph: Graph; project_id?: string; n: number; dry_run: boolean; fresh: boolean; checks?: Checks | null }) =>
    req<{ id: string; offset: number; runs: { id: string; draw: number }[] }>('POST', '/api/batches', body),
  batchState: (id: string, cursors: number[]) => req<BatchState>('GET', `/api/batches/${id}?since=${cursors.join(',')}`),
  stopBatch: (id: string) => req<{ ok: boolean }>('POST', `/api/batches/${id}/stop`),
  answerBatch: (id: string, approve: boolean) => req<{ answered: number }>('POST', `/api/batches/${id}/answer`, { approve }),
  turn: (body: { graph: Graph; source: ForkSource; turn: number }) => req<{ brick: string; messages: TurnMessage[] }>('POST', '/api/turn', body),
  why: (body: { graph: Graph; source: ForkSource; turn: number; change: Change; n: number; ask: boolean }) => req<{ id: string }>('POST', '/api/why', body),
  sweep: (body: { graph: Graph; source: ForkSource; turn: number; n: number }) => req<{ id: string }>('POST', '/api/why/sweep', body),
  experiment: (id: string) => req<ExperimentState>('GET', `/api/experiments/${id}`),
  preview: (graph: Graph) => req<Preview>('POST', '/api/preview', graph),
  firstMove: (graph: Graph, n: number) => req<{ id: string; preview: Preview }>('POST', '/api/firstmove', { graph, n }),
  stopExperiment: (id: string) => req<{ ok: boolean }>('POST', `/api/experiments/${id}/stop`),
  fork: (body: { graph: Graph; project_id?: string; source: ForkSource; turn: number; edits: { index: number; text: string }[]; n: number; dry_run: boolean; checks?: Checks | null }) =>
    req<{ id: string; offset: number; runs: { id: string; draw: number }[] }>('POST', '/api/fork', body),
}
