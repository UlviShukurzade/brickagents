import { memo } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { fmtTok, portsOf, selectFrame, useStore, type BrickNode as BrickNodeT, type Frame } from '../store'
import { argsText, historyParts, partBg, partsScaled, stopWords, type ModelSeg, type ScaledPart } from '../player'
import type { PortSpec } from '../api'

const SIDE = { top: Position.Top, bottom: Position.Bottom, left: Position.Left, right: Position.Right }

/** Where a port sits along its side, so several on one side don't overlap. */
function portStyle(p: PortSpec, i: number, n: number, kind: string): React.CSSProperties {
  if (kind === 'Model' && p.id === 'tools') return { top: '30%' }
  if (kind === 'Tool' && p.id === 'in') return { top: '35%' }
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

/** The model brick's live picture: what it is doing now, and what it was sent. */
function ModelLive({ f }: { f: Frame }) {
  const { now, clock } = f
  const ms: ModelSeg | null = now.lastModel
  if (!ms) return <div className="b-live">Waiting for the task</div>
  const fin = ms.fin
  const live = !now.done && now.active === ms
  const frac = live ? Math.min(1, (clock - ms.start) / (ms.end - ms.start)) : 1
  const think = fin.thinking || ''
  const shown = think.slice(0, Math.floor(think.length * Math.min(1, frac / 0.85)))
  const calls = fin.tool_calls ?? []
  const textFrac = think ? (frac - 0.85) / 0.15 : frac
  const say = fin.text ? fin.text.slice(0, Math.max(1, Math.floor(fin.text.length * Math.max(0, textFrac)))) : ''
  const status = live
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
  const { total, parts } = partsScaled(ms)
  return (
    <>
      <div className="b-live">
        {status[0] && <span className="now">{status[0]}</span>}
        {status[1]}
      </div>
      <div className="b-typing">
        {think && <div className="think">{shown.length > 240 ? '…' + shown.slice(-240) : shown}</div>}
        {(frac >= 0.85 || !think) &&
          (calls.length ? (
            calls.map((c) => (
              <div key={c.id} className="call">
                → {c.name}({argsText(c.arguments)})
              </div>
            ))
          ) : say ? (
            <div className="say">{say}</div>
          ) : null)}
      </div>
      <Bar parts={parts} total={total} />
      <div className="b-sub">
        Read ≈{fmtTok(total)} of the {fmtTok(ms.sent.limit)} tokens it can take
      </div>
    </>
  )
}

function ToolLive({ f, name }: { f: Frame; name: string }) {
  const { now, clock } = f
  const used = now.past.filter((s) => s.kind === 'tool' && s.call.name === name)
  const a = now.active
  const cur = !now.done && a.kind === 'tool' && a.call.name === name ? a : null
  const last = cur ?? used[used.length - 1]
  if (!last || last.kind !== 'tool') return <div className="b-live" style={{ color: 'var(--faint)' }}>Not asked for yet</div>
  return (
    <>
      <div className="b-args">{argsText(last.call.arguments)}</div>
      {!(cur && clock - cur.start < 0.5) && <div className="b-result">{last.call.result}</div>}
    </>
  )
}

function MemoryLive({ f }: { f: Frame }) {
  const ms = f.now.lastModel
  if (!ms) return null
  const { parts, total } = partsScaled(ms)
  const hist = historyParts(parts)
  return (
    <>
      <Bar parts={hist} total={total} />
      <div className="b-live">
        <span className="now">
          {hist.length} message{hist.length > 1 ? 's' : ''}
        </span>{' '}
        · ≈{fmtTok(hist.reduce((x, p) => x + p.n, 0))} tokens
      </div>
    </>
  )
}

function summary(kind: string, p: Record<string, unknown>): string {
  switch (kind) {
    case 'Model':
      return `${p.provider ?? ''} · temperature ${p.temperature}`
    case 'Memory':
      return p.keep === 'last messages' ? `Keeps the last ${p.last} messages` : 'Keeps everything so far'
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
  const played = useStore((s) => s.nodes.find((n) => n.data.kind === 'Model')?.id === id)
  const p = data.params
  const ports = portsOf(spec, p)
  const f = tab === 'build' ? frame : null
  const state = report?.error ? 'error' : report?.warning ? 'warning' : ''
  const toolName = String(p.name ?? '')

  // glow: what the recording is doing right now
  let glow = ''
  if (f) {
    const { now, clock } = f
    const a = now.active
    if (!now.done) {
      if (data.kind === 'Model' && played && a.kind === 'model') glow = 'playing'
      if (data.kind === 'Tool' && a.kind === 'tool' && a.call.name === toolName) glow = 'playing'
      if (data.kind === 'Task' && clock < 0.4) glow = 'playing'
    } else if (data.kind === 'Stop') glow = f.run.end.passed ? 'done-good' : 'done-bad'
  }

  let badge = ''
  if (f && data.kind === 'Model' && played && f.now.turn) badge = `turn ${f.now.turn} of max ${f.run.maxTurns}`
  if (f && data.kind === 'Tool') {
    if (f.ten) {
      const k = f.runs.filter((_, i) => f.ten!.states[i].past.some((s) => s.kind === 'tool' && s.call.name === toolName)).length
      badge = `used in ${k}/${f.runs.length} runs`
    } else {
      const k = f.now.past.filter((s) => s.kind === 'tool' && s.call.name === toolName).length
      if (k) badge = `used ×${k}`
    }
  }

  const sides: Record<string, PortSpec[]> = {}
  ports.forEach((x) => (sides[x.side] ||= []).push(x))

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
      {data.kind === 'Model' && (
        <Handle id="ret" type="target" position={Position.Right} className="handle hidden-port" style={{ top: '78%' }} isConnectable={false} />
      )}
      {data.kind === 'Tool' && (
        <Handle id="ret" type="source" position={Position.Left} className="handle hidden-port" style={{ top: '78%' }} isConnectable={false} />
      )}
      {state && <span className={`brick-flag ${state}`}>{state === 'error' ? '!' : '•'}</span>}
      <div className="b-body">
        <div className="b-kind">
          <span>{spec?.label ?? data.kind}</span>
          {badge && <span className="badge">{badge}</span>}
        </div>
        {data.kind === 'Task' && <div className="b-sub clamp3" style={{ color: 'var(--text)', marginTop: 3 }}>{p.task ? `“${p.task}”` : 'No task yet'}</div>}
        {data.kind === 'Model' && (
          <>
            <div className="b-title">{String(p.model || 'Choose a model')}</div>
            {f && played ? <ModelLive f={f} /> : <div className="b-sub clamp2">{String(p.instructions || summary('Model', p))}</div>}
          </>
        )}
        {data.kind === 'Tool' && (
          <>
            <div className="b-title mono">{toolName || 'unnamed'}</div>
            <div className="b-sub clamp2">{String(p.description || 'No description yet')}</div>
            {f && <ToolLive f={f} name={toolName} />}
          </>
        )}
        {data.kind === 'Memory' && (
          <>
            <div className="b-title">{p.keep === 'last messages' ? `The last ${p.last} messages` : 'Everything so far'}</div>
            <div className="b-sub">Sent again, whole, every turn</div>
            {f && <MemoryLive f={f} />}
          </>
        )}
        {data.kind === 'Router' && (
          <div className="b-sub">
            {[...ports.filter((x) => x.dir === 'out').map((x) => x.label)].join(' · ')}
          </div>
        )}
        {(data.kind === 'HumanCheck' || data.kind === 'Stop') && <div className="b-sub" style={{ color: 'var(--text)' }}>{summary(data.kind, p)}</div>}
        {data.kind === 'Stop' && f && (
          <>
            {f.now.done && (
              <div className="b-live">
                <span className="now">{stopWords(f.run.end).replace(/^./, (c) => c.toUpperCase())}</span> ·{' '}
                {f.run.end.passed ? <span style={{ color: 'var(--good)' }}>right</span> : <span style={{ color: 'var(--bad)' }}>not right</span>}
              </div>
            )}
            {f.ten && (
              <div className="dots">
                {f.runs.map((r, i) => (
                  <span key={i} className={`dot ${f.ten!.states[i].done ? (r.end.passed ? 'good' : 'bad') : ''}`} />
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
