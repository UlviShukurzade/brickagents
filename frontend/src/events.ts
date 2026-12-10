// The event log, as the backend writes it (backend/brickagents/events.py). Keep the two in step.

// thread: whose history a step belongs to (a model's own, or one call of a specialist); parent: inside a specialist, the call that asked it
// purpose: a Router's or a Check's own model call (never the agent's answer)
type Base = { seq: number; t: number; brick?: string | null; thread?: string | null; parent?: string | null; purpose?: 'route' | 'check' | null; replayed?: boolean; edited?: boolean }

export type Part = { kind: PartKind; label: string; text: string; tokens: number }
export type PartKind = 'instructions' | 'documents' | 'tools' | 'task' | 'user' | 'history' | 'tool_result'
export type ToolCall = { id: string; name: string; arguments: Record<string, unknown> | string }

export type RunStarted = Base & {
  type: 'run_started'
  task: string
  title: string
  instructions: string
  task_text: string
  tools: string[]
  provider: string
  model: string
  draw: number
  seed: number | null
  temperature: number | null
  context: number
  max_turns: number
  recorded_at: string
  from_turn?: number // run again from this turn: the turns before it came back as they were
  edits?: { index: number; text: string }[]
}
export type StepStarted = Base & { type: 'step_started'; node: 'model' | 'tool'; turn: number; tool?: string | null }
// found: which passages of the Documents the search pasted in (their numbers)
export type Sent = Base & { type: 'sent'; turn: number; parts: Part[]; cut?: Part[]; limit: number; est_tokens: number; asked?: string; found?: number[] }
export type ModelCallFinished = Base & {
  type: 'model_call_finished'
  turn: number
  text: string
  thinking: string
  tool_calls: ToolCall[]
  tool_call_as_text: boolean
  prompt_tokens: number | null
  completion_tokens: number | null
  latency_ms: number
  finish_reason: string | null
  cached?: boolean
}
export type ToolCalled = Base & {
  type: 'tool_called'
  turn: number
  id: string
  name: string
  arguments: Record<string, unknown> | string
  result: string
  valid: boolean
  dry: boolean
}
export type Routed = Base & { type: 'routed'; route: string; target: string; by?: 'model'; reply?: string; message?: string }
export type UserSaid = Base & { type: 'user_said'; message: string; index: number; of: number }
export type Checked = Base & { type: 'checked'; passed: boolean; reason: string; by: 'rule' | 'model'; fails: number; tries: number; feedback?: string; message?: string }
export type Waiting = Base & { type: 'waiting'; show: string }
export type Human = Base & { type: 'human'; approved: boolean }
export type ErrorEvent = Base & { type: 'error'; message: string; turn: number | null }
export type RunFinished = Base & {
  type: 'run_finished'
  stop_reason: 'answered' | 'turn_limit' | 'error' | 'stopped' | 'rejected' | 'check_failed'
  answer: string | null
  passed: boolean | null
  reasons: string[]
  turns: number
  seconds: number
}

export type RunEvent = RunStarted | StepStarted | Sent | ModelCallFinished | ToolCalled | Routed | UserSaid | Checked | Waiting | Human | ErrorEvent | RunFinished
