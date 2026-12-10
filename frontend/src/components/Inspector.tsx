import { useState } from 'react'
import { api, type ForkSource, type ParamSpec, type TestTry, type TurnMessage } from '../api'
import { EXPLAIN } from '../explain'
import { argsText, partBg, partsScaled, TECH, type ModelSeg } from '../player'
import { brickName, defaults, fmtTok, segBrick, selectFrame, useStore, type BrickNode } from '../store'
import WhyBox from './WhyBox'
import { kindsOf, ofTries, staleWords, triesWord, useFailures, type Failure } from './failures'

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

/** The test tries that went wrong on this brick: by how, then by test and reason; each opens at its turn. */
function FailsHere({ id }: { id: string }) {
  const fails = useFailures()
  const here = fails.by[id] ?? []
  if (!here.length) return null
  // one entry per test and way it went wrong: its first reason, and a dot for each try
  const items: { key: string; f: Failure; xs: TestTry[] }[] = []
  for (const f of here) {
    const same = items.find((it) => it.f.t.id === f.t.id && it.f.x.group === f.x.group)
    if (same) same.xs.push(f.x)
    else items.push({ key: `${f.t.id}-${f.x.run_id}`, f, xs: [f.x] })
  }
  return (
    <>
      <div className="section-title">Where the tests went wrong here</div>
      <p className="insp-text small muted">
        {ofTries(here.length, fails.tries)} went wrong on this brick. {staleWords(here)} Click one to open the run at the turn where it went
        wrong.
      </p>
      <div className="fails-here">
        {kindsOf(here).map((k) => (
          <div key={k.group}>
            <div className="fails-kind">
              <b>{k.label}</b> · {triesWord(k.n)}
            </div>
            {items
              .filter((it) => it.f.x.group === k.group)
              .map(({ key, f, xs }) => {
                const turns = [...new Set(xs.map((x) => x.turn))]
                return (
                  <div key={key} className="tt-fail">
                    <button className="tt-fail-open" onClick={() => useStore.getState().openTry(f.t, f.r, xs[0].run_id)} title="Open the run at the turn where it went wrong">
                      <span className="tt-fail-head">
                        {f.t.name} · {xs.length === 1 ? `try ${xs[0].draw}` : `${xs.length} tries`}
                        {turns.length === 1 && turns[0] ? ` · turn ${turns[0]}` : ''}
                      </span>
                      <span className="tt-fail-why">{f.x.why}</span>
                    </button>
                    {xs.length > 1 && (
                      <span className="tt-fail-dots">
                        {xs.map((x) => (
                          <button key={x.run_id} className={`tdot small ${x.passed === false ? 'bad' : 'broke'}`} title={`Try ${x.draw}: ${x.why}`} aria-label={`Open try ${x.draw}`} onClick={() => useStore.getState().openTry(f.t, f.r, x.run_id)} />
                        ))}
                      </span>
                    )}
                  </div>
                )
              })}
          </div>
        ))}
      </div>
    </>
  )
}

/** On the overview: which bricks the tests went wrong on. */
function FailsOverview() {
  const fails = useFailures()
  const nodes = useStore((s) => s.nodes)
  const kinds = useStore((s) => s.kinds)
  const where = Object.entries(fails.by)
    .map(([id, fs]) => ({ id, name: brickName(nodes, kinds, id), n: fs.length }))
    .filter((w) => w.name)
    .sort((a, b) => b.n - a.n)
  if (!where.length && !fails.unplaced) return null
  return (
    <>
      <div className="section-title">Where the tests went wrong</div>
      {where.length > 0 && (
        <p className="insp-text small">
          Of {fails.tries} tries{fails.stale === 'all' ? ' (before your latest edits)' : ''},{' '}
          {where.map((w, i) => (
            <span key={w.id}>
              {i > 0 && (i === where.length - 1 ? ' and ' : ', ')}
              {w.n}
              {i === 0 ? ' went wrong on ' : ' on '}
              <button className="tt-fail-where" onClick={() => useStore.getState().showBrick(w.id)}>
                {w.name}
              </button>
            </span>
          ))}
          . The red marks on the canvas show where.{fails.stale === 'some' ? ' Some tests ran before your latest edits.' : ''}
        </p>
      )}
      {fails.unplaced > 0 && <p className="insp-text small muted">Run the tests again to see where the older results went wrong.</p>}
    </>
  )
}

function NodeInspector({ node }: { node: BrickNode }) {
  const spec = useStore((s) => s.kinds[node.data.kind])
  const report = useStore((s) => s.analysis?.nodes[node.id])
  const x = EXPLAIN[node.data.kind]
  const specialist = node.data.kind === 'Specialist'
  const p = { ...defaults(spec), ...node.data.params }
  const shown = spec?.params.filter((ps) => !ps.show_if || Object.entries(ps.show_if).every(([k, vals]) => vals.includes(String(p[k])))) ?? []
  const named = node.data.kind === 'Tool' || specialist // tools and specialists go by the name they're asked by
  const title = named ? String(p.name || spec?.label) : node.data.kind === 'Model' ? String(p.model || 'Model') : (spec?.label ?? node.data.kind)
  return (
    <div className="inspector-inner" style={{ ['--c' as string]: spec?.color }}>
      <div className="insp-head">
        <div className="insp-cat">{spec?.label}</div>
        <h3 className={named ? 'mono' : ''}>{title}</h3>
      </div>
      {report?.error && <div className="callout error">{report.error}</div>}
      {report?.warning && <div className="callout warn">{report.warning}</div>}
      <FailsHere id={node.id} />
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
      {specialist && (
        <>
          <div className="section-title">What the asking model is told about it</div>
          <div className="didbox">
            {String(p.name || '…')}(request): {String(p.description || '(no description)')}
          </div>
        </>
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

/** Change what the model was sent on this turn, then run again from here: the turns before come back as they were. */
function ForkBox({ turn }: { turn: number }) {
  const [open, setOpen] = useState(false)
  const [messages, setMessages] = useState<TurnMessage[] | null>(null)
  const [drafts, setDrafts] = useState<Record<number, string>>({})
  const [error, setError] = useState<string | null>(null)
  const source = useStore((s): string => {
    const f = selectFrame(s)
    if (!f) return ''
    if (f.live) return s.live?.runs[s.player.run]?.id ? JSON.stringify({ run_id: s.live.runs[s.player.run].id }) : ''
    const set = s.recordings?.[s.player.set]
    return set && s.project?.template ? JSON.stringify({ template: s.project.template, set: set.id, draw: f.run.draw }) : ''
  })
  const { runFork } = useStore.getState()
  if (!source) return null
  const load = async () => {
    setOpen(true)
    setError(null)
    try {
      const r = await api.turn({ graph: useStore.getState().graph(), source: JSON.parse(source) as ForkSource, turn })
      setMessages(r.messages)
      setDrafts({})
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const edits = Object.entries(drafts)
    .filter(([i, t]) => messages && t !== messages[Number(i)].text)
    .map(([i, t]) => ({ index: Number(i), text: t }))
  const go = (n: number) => runFork(JSON.parse(source) as ForkSource, turn, edits, n)
  if (!open)
    return (
      <button className="btn small" onClick={load}>
        Change what it was sent, then run again from here
      </button>
    )
  return (
    <div className="forkbox">
      <div className="section-title">Change what it was sent</div>
      <p className="small muted" style={{ margin: 0 }}>
        Change any of these, then run again from turn {turn}. The turns before it come back as they were, without asking the model again.
      </p>
      {error && <div className="callout error">{error}</div>}
      {messages?.map((m) => (
        <label key={m.index} className="field">
          <span className="field-label">
            {m.label} <span className="tech">{m.role === 'user' ? 'user message' : m.role === 'assistant' ? 'assistant message' : 'tool message'}</span>
          </span>
          {m.calls.length > 0 && <span className="field-help">It asked for {m.calls.join(' + ')} here.</span>}
          <textarea
            className="plain"
            rows={Math.min(6, Math.max(2, (drafts[m.index] ?? m.text).split('\n').length + 1))}
            value={drafts[m.index] ?? m.text}
            onChange={(e) => setDrafts({ ...drafts, [m.index]: e.target.value })}
          />
        </label>
      ))}
      {messages && (
        <div className="rc-controls">
          <button className="btn primary small" onClick={() => go(1)}>
            ▶ Run again from here
          </button>
          <button className="btn small" onClick={() => go(10)} title="Ten tries from this turn: does the change make the same difference every time?">
            10 tries from here
          </button>
          <button className="btn small ghost" onClick={() => setOpen(false)}>
            Cancel
          </button>
        </div>
      )}
      {messages && <div className="small muted">{edits.length ? `${edits.length} change${edits.length > 1 ? 's' : ''}.` : 'Nothing changed yet: it would replay the same turn.'}</div>}
    </div>
  )
}

/** The "change one thing" box for a turn, with what it needs from the design. */
function WhyHere({ turn, brick, instructions }: { turn: number; brick: string | null; instructions: string }) {
  const source = useStore((s): string => {
    const f = selectFrame(s)
    if (!f) return ''
    if (f.live) return s.live?.runs[s.player.run]?.id ? JSON.stringify({ run_id: s.live.runs[s.player.run].id }) : ''
    const set = s.recordings?.[s.player.set]
    return set && s.project?.template ? JSON.stringify({ template: s.project.template, set: set.id, draw: f.run.draw }) : ''
  })
  const tools = useStore((s) => {
    const ids = new Set(s.edges.filter((e) => e.source === brick && e.sourceHandle === 'tools').map((e) => e.target))
    return s.nodes
      .filter((n) => ids.has(n.id))
      .map((n) => String(n.data.params.name))
      .join('\n')
  })
  if (!source) return null
  return <WhyBox key={`${source}-${turn}`} turn={turn} source={source} instructions={instructions} tools={tools ? tools.split('\n') : []} />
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
  const est = seg.sent.parts.reduce((a, p) => a + p.tokens, 0)
  const estOff = f.prompt_tokens ? ((est - f.prompt_tokens) / f.prompt_tokens) * 100 : null
  return (
    <div className="inspector-inner turn-view" style={{ ['--c' as string]: '#f4834a' }}>
      <div className="insp-head">
        <div className="insp-cat">Turn {turn}, slowly</div>
        <h3>What the model was sent</h3>
      </div>
      <p className="insp-text small muted">
        Everything below went to the model in one go. It knows nothing else: no memory of earlier turns except what is written here.
      </p>
      {seg.sent.asked && (
        <div className="look">
          A specialist, asked by another model. It starts fresh: all it knows is what it was asked, “{seg.sent.asked}”.
        </div>
      )}
      <div>
        <div className="limitbar">
          <span style={{ width: `${Math.max(0.6, pct)}%` }} />
        </div>
        <div className="small muted">
          {f.prompt_tokens ? '' : '≈'}
          {fmtTok(total)} of the {fmtTok(seg.sent.limit)} tokens it can take ({pct.toFixed(1)}%) <span className="tech">tokens: word pieces · context window</span>
        </div>
        {estOff != null && Math.abs(estOff) > 5 && (
          <div className="small muted">
            Our own estimate was {Math.abs(estOff).toFixed(0)}% {estOff > 0 ? 'high' : 'low'}{estOff < 0 ? ': the model wraps everything in its own chat format, which adds markers of its own' : ''}. The bar uses the model's own count, {fmtTok(f.prompt_tokens)}.
          </div>
        )}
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
                <span>
                  {p.label} <span className="tech">{TECH[p.kind]}</span>
                </span>
                <span className="n">≈{p.n}</span>
              </summary>
              <pre>{p.text}</pre>
            </details>
          </div>
        ))}
      </div>
      {seg.parent && (
        <div className="look">
          This turn is inside a specialist, which another model asked. Running again or changing one thing from here isn't possible yet: pick a turn of the model that asked it.
        </div>
      )}
      {seg.purpose && (
        <div className="look">
          {seg.purpose === 'route'
            ? 'This turn is the Router asking a model which way to go. The model saw only the ways out and the message, nothing of the conversation.'
            : 'This turn is the Check asking a model about the answer. The model saw only the question and the answer, nothing else.'}
        </div>
      )}
      {!seg.parent && !seg.purpose && !seg.pending && (frame.run.finished || !frame.live) && <ForkBox turn={turn} />}
      {!seg.parent && !seg.purpose && !seg.pending && (frame.run.finished || !frame.live) && <WhyHere turn={turn} brick={segBrick(frame, seg)} instructions={seg.sent.parts.find((x) => x.kind === 'instructions')?.text ?? ''} />}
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
      <FailsOverview />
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
