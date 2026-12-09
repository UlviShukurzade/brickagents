import { useState } from 'react'
import type { ParamSpec } from '../api'
import { EXPLAIN } from '../explain'
import { argsText, partBg, partsScaled, type ModelSeg } from '../player'
import { defaults, fmtTok, selectFrame, useStore, type BrickNode } from '../store'

function NumberInput({ value, spec, onCommit }: { value: unknown; spec: ParamSpec; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value ?? ''))
  const [prev, setPrev] = useState(value)
  if (prev !== value) {
    // the value changed from outside (undo, another brick): show it
    setPrev(value)
    setDraft(String(value ?? ''))
  }
  const parse = (s: string) => (spec.kind === 'int' ? parseInt(s, 10) : parseFloat(s))
  const valid = (v: number) => Number.isFinite(v) && (spec.min == null || v >= spec.min) && (spec.max == null || v <= spec.max)
  return (
    <input
      type="number"
      className={valid(parse(draft)) ? '' : 'invalid'}
      value={draft}
      step={spec.kind === 'int' ? 1 : 0.1}
      min={spec.min ?? undefined}
      max={spec.max ?? undefined}
      onChange={(e) => {
        setDraft(e.target.value)
        const v = parse(e.target.value)
        if (valid(v)) onCommit(v)
      }}
      onBlur={() => setDraft(String(value ?? ''))}
    />
  )
}

/** Text that is saved when you leave the field (or press Enter in a one-line field). */
function TextField({ value, long, mono, onCommit }: { value: unknown; long?: boolean; mono?: boolean; onCommit: (v: string) => void }) {
  const text = String(value ?? '')
  const [draft, setDraft] = useState(text)
  const [prev, setPrev] = useState(text)
  if (prev !== text) {
    setPrev(text)
    setDraft(text)
  }
  const props = {
    value: draft,
    spellCheck: !mono,
    onChange: (e: { target: { value: string } }) => setDraft(e.target.value),
    onBlur: () => draft !== text && onCommit(draft),
  }
  return long ? (
    <textarea className={mono ? 'mono' : 'plain'} rows={Math.min(8, Math.max(3, draft.split('\n').length + 1))} {...props} />
  ) : (
    <input className={mono ? 'mono' : ''} {...props} onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()} />
  )
}

/** The model's name, with the models the chosen place has right now to pick from. */
function ModelField({ value, provider, onCommit }: { value: unknown; provider: string; onCommit: (v: string) => void }) {
  const where = useStore((s) => s.models?.[provider])
  const list = where?.models ?? []
  return (
    <>
      <TextField value={value} mono onCommit={onCommit} />
      {list.length > 0 && (
        <div className="presets">
          {list.map((m) => (
            <button key={m} className={`chip ${m === value ? 'on' : ''}`} onClick={() => onCommit(m)}>
              {m}
            </button>
          ))}
        </div>
      )}
      {where && !where.ok && <span className="param-help" style={{ color: 'var(--warn)' }}>{where.help}</span>}
    </>
  )
}

function ParamField({ node, spec }: { node: BrickNode; spec: ParamSpec }) {
  const update = useStore((s) => s.updateParams)
  const value = node.data.params[spec.name] ?? spec.default
  const set = (v: unknown) => update(node.id, { [spec.name]: v })
  let input
  if (spec.kind === 'bool')
    input = (
      <button className={`toggle ${value ? 'on' : ''}`} onClick={() => set(!value)} role="switch" aria-checked={!!value}>
        <span />
      </button>
    )
  else if (spec.kind === 'choice') {
    const choices = spec.choices ?? []
    input =
      choices.length <= 3 ? (
        <div className="segmented">
          {choices.map((c) => (
            <button key={c} className={c === value ? 'active' : ''} onClick={() => set(c)}>
              {c}
            </button>
          ))}
        </div>
      ) : (
        <select value={String(value)} onChange={(e) => set(e.target.value)}>
          {choices.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      )
  } else if (spec.kind === 'int' || spec.kind === 'float') input = <NumberInput value={value} spec={spec} onCommit={set} />
  else if (spec.name === 'model') input = <ModelField value={value} provider={String(node.data.params.provider ?? 'lmstudio')} onCommit={set} />
  else input = <TextField value={value} long={spec.kind === 'longtext'} mono={spec.name === 'name'} onCommit={set} />
  return (
    <div className={`param ${spec.kind === 'bool' ? 'inline' : ''}`}>
      <span className="param-label">{spec.label}</span>
      {input}
      {spec.help && spec.kind !== 'bool' && <span className="param-help">{spec.help}</span>}
      {spec.help && spec.kind === 'bool' && <span className="param-help" style={{ flexBasis: '100%' }} />}
    </div>
  )
}

function NodeInspector({ node }: { node: BrickNode }) {
  const spec = useStore((s) => s.kinds[node.data.kind])
  const report = useStore((s) => s.analysis?.nodes[node.id])
  const x = EXPLAIN[node.data.kind]
  const p = { ...defaults(spec), ...node.data.params }
  const shown = spec?.params.filter((ps) => !ps.show_if || Object.entries(ps.show_if).every(([k, vals]) => vals.includes(String(p[k])))) ?? []
  const title =
    node.data.kind === 'Tool' ? String(p.name || 'Tool') : node.data.kind === 'Model' ? String(p.model || 'Model') : (spec?.label ?? node.data.kind)
  return (
    <div className="inspector-inner" style={{ ['--c' as string]: spec?.color }}>
      <div className="insp-head">
        <div className="insp-cat">{spec?.label}</div>
        <h3 className={node.data.kind === 'Tool' ? 'mono' : ''}>{title}</h3>
      </div>
      {report?.error && <div className="callout error">{report.error}</div>}
      {report?.warning && <div className="callout warn">{report.warning}</div>}
      {x && (
        <div className="explain">
          <p className="insp-text">{x.what}</p>
          {x.why && (
            <div>
              <span className="k">Why it matters</span>
              {x.why}
            </div>
          )}
          <div className="look">{x.look}</div>
        </div>
      )}
      {node.data.kind === 'Tool' && (
        <>
          <div className="section-title">What the model is told about it</div>
          <div className="didbox">
            {String(p.name)}(
            {String(p.inputs ?? '')
              .split('\n')
              .map((l) => l.split(':')[0].trim())
              .filter(Boolean)
              .join(', ')}
            ): {String(p.description || '(no description)')}
          </div>
        </>
      )}
      <div className="section-title">Settings</div>
      <div className="params">
        {shown.map((ps) => (
          <ParamField key={ps.name} node={node} spec={ps} />
        ))}
      </div>
    </div>
  )
}

function TurnView({ turn }: { turn: number }) {
  const frame = useStore(selectFrame)
  const reached = frame?.run.segs.find((s): s is ModelSeg => s.kind === 'model' && s.turn === turn && s.start <= frame.clock)
  if (!frame || !reached)
    return (
      <div className="inspector-inner">
        <div className="empty-body">This turn hasn't happened yet.</div>
      </div>
    )
  const seg = reached
  const { total, parts } = partsScaled(seg)
  const f = seg.fin
  const calls = f.tool_calls ?? []
  const results = frame.run.segs.filter((s) => s.kind === 'tool' && s.turn === turn && s.start <= frame.clock)
  const pct = (total / seg.sent.limit) * 100
  const cut = seg.sent.cut ?? []
  return (
    <div className="inspector-inner turn-view" style={{ ['--c' as string]: '#f4834a' }}>
      <div className="insp-head">
        <div className="insp-cat">Turn {turn}, slowly</div>
        <h3>What the model was sent</h3>
      </div>
      <p className="insp-text small muted">
        Everything below went to the model in one go. It knows nothing else: no memory of earlier turns except what is written here.
      </p>
      <div>
        <div className="limitbar">
          <span style={{ width: `${Math.max(0.6, pct)}%` }} />
        </div>
        <div className="small muted">
          ≈{fmtTok(total)} of the {fmtTok(seg.sent.limit)} tokens it can take ({pct.toFixed(1)}%)
        </div>
        <div className="cbar big">
          {parts.map((p, i) => (
            <span key={i} style={{ width: `${((p.n / total) * 100).toFixed(2)}%`, background: partBg(p.kind) }} />
          ))}
        </div>
      </div>
      <div>
        {parts.map((p, i) => (
          <div className="part" key={i}>
            <span className="sw" style={{ background: partBg(p.kind) }} />
            <details>
              <summary>
                <span>{p.label}</span>
                <span className="n">≈{p.n}</span>
              </summary>
              <pre>{p.text}</pre>
            </details>
          </div>
        ))}
      </div>
      {cut.length > 0 && (
        <>
          <div className="section-title">Cut by Memory: not sent</div>
          {cut.map((p, i) => (
            <div className="part cut-part" key={i}>
              <span className="sw" style={{ background: partBg(p.kind) }} />
              <details>
                <summary>
                  <span>{p.label}</span>
                  <span className="n">≈{p.tokens}</span>
                </summary>
                <pre>{p.text}</pre>
              </details>
            </div>
          ))}
          <p className="small muted" style={{ margin: 0 }}>
            Memory keeps only the last messages. These were left out, so the model can't know them on this turn.
          </p>
        </>
      )}
      {seg.pending && (
        <div className="look">
          It's working on this turn now. {f.thinking ? 'What it is writing to itself so far is below.' : ''}
        </div>
      )}
      {f.thinking && (
        <>
          <div className="section-title">What it wrote to itself first</div>
          <div className="thinkbox">{f.thinking}</div>
          <p className="small muted" style={{ margin: 0 }}>
            The model's own account before acting. It's a claim about its reasons, not proof of them.
          </p>
        </>
      )}
      {!seg.pending && <div className="section-title">What it did</div>}
      {seg.pending ? null : calls.length ? (
        calls.map((c) => (
          <div className="didbox" key={c.id}>
            → {c.name}({argsText(c.arguments)})
          </div>
        ))
      ) : (
        <div className="didbox answer">{f.text || '(nothing)'}</div>
      )}
      {results.length > 0 && (
        <>
          <div className="section-title">What came back</div>
          {results.map((r) => (r.kind === 'tool' ? <div className="didbox result" key={r.call.id}>{r.call.result}</div> : null))}
          <p className="small muted" style={{ margin: 0 }}>
            This result is added to Memory. The model reads it on its next turn, along with everything else again.
          </p>
        </>
      )}
      <p className="small muted" hidden={seg.pending}>
        {f.cached ? 'This answer came from the recording, not the model. ' : ''}This turn took {(f.latency_ms / 1000).toFixed(1)} s. The model read {fmtTok(f.prompt_tokens)} tokens and wrote {fmtTok(f.completion_tokens)}
        {f.thinking ? ', most of them thinking' : ''}.
      </p>
    </div>
  )
}

function Overview() {
  const analysis = useStore((s) => s.analysis)
  const hasRecording = useStore((s) => !!s.recordings?.length)
  return (
    <div className="inspector-inner">
      <div className="insp-head plain">
        <div className="insp-cat">Your agent</div>
        <h3>{analysis?.ok ? 'Ready' : 'Not finished yet'}</h3>
      </div>
      {analysis && !analysis.ok && (
        <div className="callout warn">
          <ul className="issues">
            {analysis.issues.map((i) => (
              <li key={i}>{i}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="insp-text">
        An agent is a loop. The Model reads everything it is sent, then either asks for a tool or answers. A tool's result goes back into Memory, and
        the Model reads it all again on the next turn. The loop ends at Stop.
      </p>
      {hasRecording && (
        <div className="look">
          Press play on the card over the canvas to watch recorded runs go round the loop. Click a turn under the canvas to see exactly what the model
          was sent.
        </div>
      )}
      <div className="section-title">Try</div>
      <p className="insp-text small muted">
        Click a brick to read what it does and change its settings. Click a brick in the palette to add it, already wired. A brick turns red when
        something about it needs fixing, and says what.
      </p>
    </div>
  )
}

export default function Inspector() {
  const node = useStore((s) => {
    const sel = s.nodes.filter((n) => n.selected)
    return sel.length === 1 ? sel[0] : null
  })
  const turn = useStore((s) => s.selTurn)
  return <aside className="inspector">{node ? <NodeInspector node={node} /> : turn != null ? <TurnView turn={turn} /> : <Overview />}</aside>
}
