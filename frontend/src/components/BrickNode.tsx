import { memo } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { dotClass, fmtTok, portsOf, segBrick, selectFrame, useStore, type BrickNode as BrickNodeT, type Frame } from '../store'
import { argsText, historyParts, moveLabel, partBg, partsScaled, stopWords, turnsBefore, type ModelSeg, type ScaledPart, type Seg } from '../player'
import type { PortSpec } from '../api'
import { kindsOf, ofTries, staleWords, useFailures } from './failures'

const SIDE = { top: Position.Top, bottom: Position.Bottom, left: Position.Left, right: Position.Right }

/** Where a port sits along its side, so several on one side don't overlap. */
function portStyle(p: PortSpec, i: number, n: number, kind: string): React.CSSProperties {
  if ((kind === 'Model' || kind === 'Specialist') && p.id === 'tools') return { top: '30%' }
  if ((kind === 'Tool' && p.id === 'in') || (kind === 'Specialist' && p.id === 'asked')) return { top: '35%' }
  if (n <= 1) return {}
  const pct = `${((i + 1) / (n + 1)) * 100}%`
  return p.side === 'top' || p.side === 'bottom' ? { left: pct } : { top: pct }
}

export function Bar({ parts, total }: { parts: ScaledPart[]; total: number }) {
  return (
    <div className="cbar">
      {parts.map((p, i) => (
        <span key={i} style={{ width: `${((p.n / total) * 100).toFixed(2)}%`, background: partBg(p.kind) }} />
      ))}
    </div>
  )
}

/**
 * The pile: everything the model was sent on this turn, one block per piece, sized by its tokens.
 * What's new since its previous turn is marked; what Memory cut sits above, faded and crossed out.
 * It is sent again, whole, every turn: that's all the model knows.
 */
function Pile({ parts, total, fresh, cut }: { parts: ScaledPart[]; total: number; fresh: number; cut: { label: string; text: string }[] }) {
  // the pile grows with what it was sent: ~30 px for a first turn, up to 80 px for a long run
  const MAX = Math.round(Math.min(80, Math.max(28, 28 + 18 * Math.log2(Math.max(1, total) / 300))))
  // more than 9 pieces: the oldest of the conversation fold into one block, so the pile stays readable
  const head = parts.filter((p) => ['instructions', 'documents', 'tools'].includes(p.kind))
  const talk = parts.slice(head.length)
  const shown: (ScaledPart & { k: number; n0?: number })[] = head.map((p, k) => ({ ...p, k }))
  const keep = 9 - head.length
  if (talk.length > keep) {
    const old = talk.slice(0, talk.length - keep + 1)
    shown.push({ kind: 'history', label: `${old.length} earlier messages`, text: old.map((p) => p.text).join('\n'), n: old.reduce((a, p) => a + p.n, 0), k: head.length })
    talk.slice(talk.length - keep + 1).forEach((p, j) => shown.push({ ...p, k: parts.length - (keep - 1) + j }))
  } else talk.forEach((p, j) => shown.push({ ...p, k: head.length + j }))
  return (
    <div className="pile" title="Everything the model was sent on this turn. It is sent again, whole, every turn.">
      {cut.length > 0 && (
        <div className="pile-cut" title={cut.map((c) => c.text).join('\n')}>
          {cut.length} cut by Memory: the model can't see {cut.length === 1 ? 'it' : 'them'}
        </div>
      )}
      {shown.map((p) => {
        const h = Math.max(4, Math.round((p.n / total) * MAX))
        const isNew = p.k >= parts.length - fresh
        return (
          <div key={p.k} className={`pile-part ${isNew ? 'new' : ''}`} style={{ height: h, background: partBg(p.kind) }} title={`${p.label} (≈${fmtTok(p.n)} tokens)\n${p.text.slice(0, 300)}`}>
            {h >= 13 && (
              <span className="pile-label">
                {p.label}
                {isNew ? ' · new' : ''}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}

/** Across ten runs: what this model did on its first turn, and how often ("7 ask search_shelf · 3 answer"). */
function firstMoves(f: Frame, id: string): string {
  const counts: Record<string, number> = {}
  let seen = 0
  f.runs.forEach((_, i) => {
    const s = f.ten!.states[i].past.find((x): x is ModelSeg => x.kind === 'model' && !x.purpose && segBrick(f, x) === id)
    if (!s || s.pending) return
    seen++
    const m = moveLabel(s)
    counts[m] = (counts[m] ?? 0) + 1
  })
  if (!seen) return ''
  const words = (m: string, n: number) => (m === 'answer' ? `answer${n === 1 ? 's' : ''}` : m === 'wrote the call as text' ? 'wrote it as text' : `ask${n === 1 ? 's' : ''} ${m}`)
  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([m, n]) => `${n} ${words(m, n)}`)
    .join(' · ')
}

/** The steps of the run so far that belong to this brick. */
const mine = (f: Frame, id: string, upTo = f.clock) => f.run.segs.filter((s) => s.start <= upTo && segBrick(f, s) === id)
const lastModelOf = (f: Frame, id: string) => [...mine(f, id)].reverse().find((s): s is ModelSeg => s.kind === 'model') ?? null

/** The model brick's live picture: what it is doing now, and what it was sent. */
function ModelLive({ f, id }: { f: Frame; id: string }) {
  const { now, clock } = f
  const ms = lastModelOf(f, id)
  if (!ms) return <div className="b-live">{f.live && !now.done ? 'Waiting for its turn' : 'Waiting for the task'}</div>
  const fin = ms.fin
  const live = !now.done && now.active === ms
  const calls = fin.tool_calls ?? []
  const think = fin.thinking || ''
  let shown = think
  let say = fin.text || ''
  let status: [string, string]
  if (ms.pending) {
    // a live call in progress: show exactly what has streamed in so far
    status = say ? ['Writing', ''] : think ? ['Thinking', ' (to itself)'] : ['Reading', ' what it was sent']
  } else {
    const frac = live && !f.live ? Math.min(1, (clock - ms.start) / (ms.end - ms.start)) : 1
    shown = think.slice(0, Math.floor(think.length * Math.min(1, frac / 0.85)))
    const textFrac = think ? (frac - 0.85) / 0.15 : frac
    say = frac >= 0.85 || !think ? say.slice(0, Math.max(1, Math.floor(say.length * Math.max(0, textFrac)))) : ''
    status = live
      ? frac < 0.12
        ? ['Reading', ' what it was sent']
        : frac < 0.85 && think
          ? ['Thinking', ' (to itself)']
          : calls.length
            ? ['Asks for', ` ${calls.map((x) => x.name).join(' + ')}`]
            : ['Answers', '']
      : calls.length
        ? ['', `Asked for ${calls.map((x) => x.name).join(' + ')}`]
        : ['', fin.text ? 'Answered' : '']
  }
  const { total, parts } = partsScaled(ms)
  // what's new since this model's previous turn in the same conversation
  const prev = [...f.run.segs].reverse().find((s): s is ModelSeg => s.kind === 'model' && s.start < ms.start && s.brick === ms.brick && (s.sent.thread ?? null) === (ms.sent.thread ?? null))
  const all = (s: ModelSeg) => s.sent.parts.length + (s.sent.cut ?? []).length
  const fresh = prev ? Math.min(parts.length, Math.max(0, all(ms) - all(prev))) : parts.length
  return (
    <>
      <div className="b-live">
        {status[0] && <span className="now">{status[0]}</span>}
        {status[1]}
        {fin.cached && <span className="badge-cached"> · from the recording</span>}
      </div>
      <div className="b-typing">
        {shown && <div className="think">{shown.length > 240 ? '…' + shown.slice(-240) : shown}</div>}
        {calls.length && !ms.pending
          ? calls.map((c) => (
              <div key={c.id} className="call">
                → {c.name}({argsText(c.arguments)})
              </div>
            ))
          : say && <div className="say">{say.length > 260 ? '…' + say.slice(-260) : say}</div>}
      </div>
      <Pile parts={parts} total={total} fresh={fresh} cut={ms.sent.cut ?? []} />
      <div className="b-sub">
        Read {ms.fin.prompt_tokens ? '' : '≈'}
        {fmtTok(total)} of the {fmtTok(ms.sent.limit)} tokens it can take
        {ms.sent.cut?.length ? ` · ${ms.sent.cut.length} cut` : ''}
      </div>
    </>
  )
}

function ToolLive({ f, id }: { f: Frame; id: string }) {
  const { now, clock } = f
  const segs = mine(f, id).filter((s): s is Extract<Seg, { kind: 'tool' }> => s.kind === 'tool')
  const last = segs[segs.length - 1]
  if (!last) return <div className="b-live" style={{ color: 'var(--faint)' }}>Not asked for yet</div>
  const current = !now.done && now.active === last
  return (
    <>
      <div className="b-args">{argsText(last.call.arguments)}</div>
      {!(current && clock - last.start < 0.5 && !f.live) && (
        <div className={`b-result ${last.call.dry ? 'dry' : ''}`}>{last.call.dry ? 'Faked (dry run): nothing was done' : last.call.result}</div>
      )}
    </>
  )
}

function MemoryLive({ f, model }: { f: Frame; model: string | null }) {
  const ms = model ? lastModelOf(f, model) : null
  if (!ms) return null
  const { parts, total } = partsScaled(ms)
  const hist = historyParts(parts)
  const cut = ms.sent.cut?.length ?? 0
  return (
    <>
      <Bar parts={hist} total={total} />
      <div className="b-live">
        <span className="now">
          {hist.length} message{hist.length === 1 ? '' : 's'}
        </span>{' '}
        · ≈{fmtTok(hist.reduce((x, p) => x + p.n, 0))} tokens
        {cut > 0 && <span style={{ color: 'var(--warn)' }}> · {cut} cut</span>}
      </div>
    </>
  )
}

const lines = (v: unknown) =>
  String(v ?? '')
    .split('\n')
    .map((x) => x.trim())
    .filter(Boolean)

/** A Conversation: the person's messages, the one being answered now picked out. */
function ConversationLive({ f, p }: { f: Frame | null; p: Record<string, unknown> }) {
  const msgs = f ? lines(f.run.task) : lines(p.messages)
  const said = f ? [...f.run.segs].reverse().find((s) => s.kind === 'said' && s.start <= f.clock) : undefined
  const cur = said?.kind === 'said' ? said.index : -1
  if (!msgs.length) return <div className="b-sub">No messages yet</div>
  return (
    <div className="b-msgs">
      {msgs.slice(0, 5).map((m, i) => (
        <div key={i} className={`b-msg ${i === cur ? 'now' : i < cur ? 'past' : ''}`}>
          <span className="b-msg-n">{i + 1}</span>
          <span className="b-msg-t">{m}</span>
        </div>
      ))}
      {msgs.length > 5 && <div className="b-sub">+{msgs.length - 5} more</div>}
    </div>
  )
}

/** What a Check looks at, in a few words. */
function checkSummary(p: Record<string, unknown>): string {
  if (p.checks === 'a model') return `A model answers: ${String(p.question || '…')}`
  const bits = [
    ...lines(p.must_contain).map((w) => `has “${w}”`),
    ...lines(p.must_not_contain).map((w) => `no “${w}”`),
    p.json ? 'valid JSON' : '',
    Number(p.max_words) ? `at most ${p.max_words} words` : '',
  ].filter(Boolean)
  return bits.length ? bits.join(' · ') : 'Nothing to check yet'
}

/** The passages a Documents brick's search pasted in, on the turn shown. */
function DocumentsLive({ f, id, p }: { f: Frame; id: string; p: Record<string, unknown> }) {
  const readers = useStore((s) => s.edges.filter((e) => e.source === id && e.targetHandle === 'knowledge').map((e) => e.target).join(','))
  const pool = String(p.documents ?? '')
    .split(/\n\s*\n/)
    .map((x) => x.trim())
    .filter(Boolean)
  const seg = [...f.run.segs].reverse().find((s): s is ModelSeg => s.kind === 'model' && s.start <= f.clock && readers.split(',').includes(segBrick(f, s) ?? ''))
  if (!seg || !seg.sent.found) return null
  const found = seg.sent.found
  // the passages exactly as that turn was sent them (the documents may have changed since)
  const pasted = (seg.sent.parts.find((x) => x.kind === 'documents')?.text ?? '').split('\n').filter((l) => /^\[\d+\] /.test(l))
  return (
    <div className="b-live">
      {found.length ? (
        <>
          <span className="now">Pasted {found.length}</span> of {pool.length} for turn {seg.turn}:
          {pasted.map((l, k) => (
            <div key={k} className="b-passage">
              {l.slice(0, 74)}
              {l.length > 74 ? '…' : ''}
            </div>
          ))}
        </>
      ) : (
        <>
          <span className="now">Nothing matched</span> on turn {seg.turn}
        </>
      )}
    </div>
  )
}

/** "turn 7 of max 8", or in a Conversation "turn 7 (2 of 8 for this message)". */
const turnBadge = (turn: number, before: number, max: number) => (before ? `turn ${turn} (${turn - before} of ${max} for this message)` : `turn ${turn} of max ${max}`)

function summary(kind: string, p: Record<string, unknown>): string {
  switch (kind) {
    case 'Model':
      return `${p.provider ?? ''} · temperature ${p.temperature}${p.thinking ? ' · thinks first' : ''}`
    case 'Stop':
      return `When it answers, or after ${p.max_turns} turns`
    case 'HumanCheck':
      return `Asks a person to approve ${p.show}`
    default:
      return ''
  }
}

function BrickView({ id, data, selected }: NodeProps<BrickNodeT>) {
  const spec = useStore((s) => s.kinds[data.kind])
  const report = useStore((s) => s.analysis?.nodes[id])
  const frame = useStore(selectFrame)
  const tab = useStore((s) => s.tab)
  const memoryOf = useStore((s) => (data.kind === 'Memory' ? (s.edges.find((e) => e.source === id && e.sourceHandle === 'out')?.target ?? null) : null))
  const p = data.params
  const ports = portsOf(spec, p)
  const f = tab === 'build' ? frame : null
  const state = report?.error ? 'error' : report?.warning ? 'warning' : ''
  const toolName = String(p.name ?? '')

  // glow: what the run is doing right now
  let glow = ''
  let badge = ''
  if (f) {
    const { now, clock, run } = f
    const a = now.active
    if (!now.done && a && segBrick(f, a) === id && a.kind !== 'done') glow = 'playing'
    if ((data.kind === 'Task' || data.kind === 'Conversation') && clock < 0.4 && !now.done) glow = 'playing'
    if (data.kind === 'Stop' && run.finished && now.done && segBrick(f, run.segs[run.segs.length - 1]) === id)
      glow = run.end.stop_reason === 'answered' && run.end.passed !== false ? 'done-good' : 'done-bad'
    if (data.kind === 'Model') {
      const ms = lastModelOf(f, id)
      if (ms) badge = turnBadge(ms.turn, turnsBefore(run, ms.start), run.maxTurns)
    }
    if (data.kind === 'Specialist') {
      // how often it was asked: once per call, each a fresh start
      const k = mine(f, id).filter((s) => s.kind === 'tool').length
      const ms = lastModelOf(f, id)
      if (ms && !now.done && now.active?.brick === id) badge = turnBadge(ms.turn, turnsBefore(run, ms.start), run.maxTurns)
      else if (k) badge = `asked ×${k}`
    }
    if (data.kind === 'Tool') {
      if (f.ten) {
        const k = f.runs.filter((_, i) => f.ten!.states[i].past.some((s) => s.kind === 'tool' && (s.brick ?? f.fallback.tools[s.call.name]) === id)).length
        badge = `used in ${k}/${f.runs.length} runs`
      } else {
        const k = mine(f, id).filter((s) => s.kind === 'tool').length
        if (k) badge = `used ×${k}`
      }
    }
  }

  const sides: Record<string, PortSpec[]> = {}
  ports.forEach((x) => (sides[x.side] ||= []).push(x))
  const routeSeg = f ? [...mine(f, id)].reverse().find((s) => s.kind === 'route') : undefined
  const checkSeg = f ? [...mine(f, id)].reverse().find((s) => s.kind === 'check') : undefined
  const odds = f?.ten && data.kind === 'Model' ? firstMoves(f, id) : '' // worked out once per frame
  const humanSeg = f ? [...mine(f, id)].reverse().find((s) => s.kind === 'waiting' || s.kind === 'human') : undefined
  // the tests: how many of their tries went wrong on this brick
  const fails = useFailures()
  const here = tab === 'build' ? (fails.by[id] ?? []) : []
  const failTitle = here.length
    ? `${ofTries(here.length, fails.tries)} went wrong here:\n${kindsOf(here)
        .map((k) => `• ${k.label} (${k.n})`)
        .join('\n')}\n${staleWords(here) ? `${staleWords(here)}\n` : ''}Select the brick to see them and open each one.`
    : ''

  return (
    <div
      className={`brick k-${data.kind} ${selected ? 'selected' : ''} ${state} ${glow}`}
      style={{ ['--c' as string]: spec?.color ?? '#888' }}
      title={report?.error || report?.warning || spec?.description}
    >
      {ports.map((port) => {
        const list = sides[port.side]
        const i = list.indexOf(port)
        return (
          <Handle
            key={port.id}
            id={port.id}
            type={port.dir === 'in' ? 'target' : 'source'}
            position={SIDE[port.side]}
            className={`handle port-${port.kind}`}
            style={portStyle(port, i, list.length, data.kind)}
            title={port.label || undefined}
          />
        )
      })}
      {(data.kind === 'Model' || data.kind === 'Specialist') && (
        <Handle id="ret" type="target" position={Position.Right} className="handle hidden-port" style={{ top: '78%' }} isConnectable={false} />
      )}
      {data.kind === 'Specialist' && (
        <Handle id="retout" type="source" position={Position.Left} className="handle hidden-port" style={{ top: '78%' }} isConnectable={false} />
      )}
      {data.kind === 'Tool' && (
        <Handle id="ret" type="source" position={Position.Left} className="handle hidden-port" style={{ top: '78%' }} isConnectable={false} />
      )}
      {state && <span className={`brick-flag ${state}`}>{state === 'error' ? '!' : '•'}</span>}
      {here.length > 0 && (
        <span className={`brick-fails ${here.every((x) => x.stale) ? 'stale' : ''}`} title={failTitle}>
          ✕ {here.length} of {fails.tries}
        </span>
      )}
      <div className="b-body">
        <div className="b-kind">
          <span>{spec?.label ?? data.kind}</span>
          {badge && <span className="badge">{badge}</span>}
        </div>
        {data.kind === 'Task' && (
          <div className="b-sub clamp3" style={{ color: 'var(--text)', marginTop: 3 }}>
            {p.task ? `“${p.task}”` : 'No task yet'}
          </div>
        )}
        {data.kind === 'Conversation' && <ConversationLive f={f} p={p} />}
        {data.kind === 'Documents' && (
          <>
            <div className="b-title">
              {
                String(p.documents ?? '')
                  .split(/\n\s*\n/)
                  .filter((x) => x.trim()).length
              }{' '}
              passages
            </div>
            <div className="b-sub">The best {String(p.top)} are pasted in, each turn</div>
            {f && <DocumentsLive f={f} id={id} p={p} />}
          </>
        )}
        {data.kind === 'Check' && (
          <>
            <div className="b-sub" style={{ color: 'var(--text)' }}>
              {checkSummary(p)}
            </div>
            {checkSeg?.kind === 'check' && (
              <div className="b-live">
                {checkSeg.check.passed ? (
                  <span className="now" style={{ color: 'var(--good)' }}>
                    Passed
                  </span>
                ) : (
                  <span className="now" style={{ color: 'var(--bad)' }}>
                    Failed
                  </span>
                )}
                {!checkSeg.check.passed && <>: {checkSeg.check.reason}</>}
                <span className="muted">
                  {' '}
                  · {checkSeg.check.feedback ? `sent back, try ${checkSeg.check.fails + 1} of ${checkSeg.check.tries}` : checkSeg.check.passed ? '' : 'the run ends'}
                </span>
              </div>
            )}
          </>
        )}
        {data.kind === 'Model' && (
          <>
            <div className="b-title">{String(p.model || 'Choose a model')}</div>
            {odds && <div className="b-odds">First move, {f!.runs.length} runs: {odds}</div>}
            {f && lastModelOf(f, id) ? <ModelLive f={f} id={id} /> : <div className="b-sub clamp2">{String(p.instructions || summary('Model', p))}</div>}
          </>
        )}
        {data.kind === 'Specialist' && (
          <>
            <div className="b-title mono">{toolName || 'unnamed'}</div>
            <div className="b-model">
              a model of its own · <span className="mono">{String(p.model || 'choose one')}</span>
            </div>
            {f && lastModelOf(f, id) ? <ModelLive f={f} id={id} /> : <div className="b-sub clamp2">{String(p.description || 'Nothing yet about what it’s good at')}</div>}
          </>
        )}
        {data.kind === 'Tool' && (
          <>
            <div className="b-title mono">{toolName || 'unnamed'}</div>
            <div className="b-sub clamp2">{String(p.description || 'No description yet')}</div>
            {f && <ToolLive f={f} id={id} />}
          </>
        )}
        {data.kind === 'Memory' && (
          <>
            <div className="b-title">{p.keep === 'last messages' ? `The last ${p.last} messages` : 'Everything so far'}</div>
            <div className="b-sub">Sent again, whole, every turn</div>
            {f && <MemoryLive f={f} model={memoryOf} />}
          </>
        )}
        {data.kind === 'Router' && (
          <>
            <div className="b-decides">{p.decides === 'a model' ? <>a model decides · <span className="mono">{String(p.model || 'choose one')}</span></> : 'a rule decides: words to look for'}</div>
            <div className="b-sub">{ports.filter((x) => x.dir === 'out').map((x) => x.label).join(' · ')}</div>
            {routeSeg?.kind === 'route' && (
              <div className="b-live">
                Went <span className="now">{routeSeg.route}</span>
                {routeSeg.by === 'model' && <span className="muted"> · the model said “{(routeSeg.reply ?? '').slice(0, 40)}”</span>}
              </div>
            )}
          </>
        )}
        {(data.kind === 'HumanCheck' || data.kind === 'Stop') && (
          <div className="b-sub" style={{ color: 'var(--text)' }}>
            {summary(data.kind, p)}
          </div>
        )}
        {data.kind === 'HumanCheck' && humanSeg && (
          <div className="b-live">
            {humanSeg.kind === 'waiting' ? (
              <span className="now" style={{ color: 'var(--warn)' }}>
                Waiting for you (see the card)
              </span>
            ) : humanSeg.kind === 'human' && humanSeg.approved ? (
              <span style={{ color: 'var(--good)' }}>Approved</span>
            ) : (
              <span style={{ color: 'var(--bad)' }}>Said no</span>
            )}
          </div>
        )}
        {data.kind === 'Stop' && f && (
          <>
            {f.run.finished && f.now.done && segBrick(f, f.run.segs[f.run.segs.length - 1]) === id && (
              <div className="b-live">
                <span className="now">{stopWords(f.run.end).replace(/^./, (c) => c.toUpperCase())}</span>
                {f.run.end.passed != null && (
                  <>
                    {' · '}
                    {f.run.end.passed ? <span style={{ color: 'var(--good)' }}>right</span> : <span style={{ color: 'var(--bad)' }}>not right</span>}
                  </>
                )}
              </div>
            )}
            {f.ten && (
              <div className="dots">
                {f.runs.map((r, i) => (
                  <span key={i} className={`dot ${dotClass(r, f.ten!.states[i].done)}`} />
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

export default memo(BrickView)
