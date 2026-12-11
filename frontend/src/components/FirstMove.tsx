import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type FirstResult, type PathStep, type Preview } from '../api'
import { partBg } from '../player'
import { anyPaid, brickName, fmtTok, modelsKey, useStore } from '../store'

/** What a first move is, in plain words: "1 of 5 asks…", "4 of 5 ask…". */
const moveWords = (m: string, n: number) => {
  const s = n === 1 ? 's' : ''
  if (m === 'ended') return `end${s} before any model is asked`
  return m === 'answer' ? `answer${s} straight away` : m === 'wrote the call as text' ? `write${s} a tool call out as text` : `ask${s} for ${m}`
}

const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1)

/** The Routers, Checks and Human checks a run passes before its first Model, in plain words. */
function pathWords(path: PathStep[], waits: string | null | undefined, name: (id: string) => string): string[] {
  const lines = path.map((s) =>
    s.type === 'Router'
      ? `${cap(name(s.brick))} sends the task its “${s.route}” way${s.route === 'otherwise' && s.by === 'rule' ? ': none of its words are in it' : ''}.`
      : s.type === 'Check'
        ? s.passed
          ? `The task passes ${name(s.brick)}.`
          : `The task doesn't pass ${name(s.brick)} (${s.reason}), so the reason goes on instead of the task.`
        : `${cap(name(s.brick))} waits for a person. This assumes they approve.`,
  )
  if (waits) lines.push(`${cap(name(waits))} decides by a model, so each try asks it first.`)
  return lines
}

type Tried = {
  sig: string
  status: 'running' | 'done' | 'error'
  n: number
  counts: Record<string, number>
  done: number
  error?: string | null
  byBrick: Record<string, Record<string, number>>
  picks: Record<string, number>
  previews: Record<string, Preview>
}

/**
 * Before you run: the canvas answers every edit. A second after you stop changing the design, this shows
 * what the first model will be sent on its first turn (no model needed), and what it does first across
 * five tries (the same tries a run starts with, so an unchanged design comes back from the recording).
 */
export default function FirstMove() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const kinds = useStore((s) => s.kinds)
  const ok = useStore((s) => !!s.analysis?.ok)
  const paid = useStore((s) => anyPaid(modelsKey(s)))
  // the design without where its bricks sit: moving a brick isn't a change
  const sig = useMemo(
    () => JSON.stringify([nodes.map((n) => [n.id, n.data.kind, n.data.params]), edges.map((e) => [e.source, e.sourceHandle, e.target, e.targetHandle])]),
    [nodes, edges],
  )
  // open on a wide screen, folded on a narrow one (it would cover the run card); then whatever you last chose
  const [open, setOpenState] = useState(() => {
    try {
      const saved = localStorage.getItem('brickagents:firstMoveOpen')
      if (saved != null) return saved === '1'
    } catch {
      /* storage unavailable */
    }
    return window.innerWidth >= 1280
  })
  const setOpen = (v: boolean) => {
    setOpenState(v)
    try {
      localStorage.setItem('brickagents:firstMoveOpen', v ? '1' : '0')
    } catch {
      /* storage unavailable */
    }
  }
  const [preview, setPreview] = useState<Preview | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [tried, setTried] = useState<Tried | null>(null)
  const [before, setBefore] = useState<Tried | null>(null) // the last finished tries, for the design before the last change
  const [askedFor, setAskedFor] = useState('') // a paid model: the design you said yes to trying
  const lastDone = useRef<Tried | null>(null)
  const running = useRef<string | null>(null)

  useEffect(() => {
    if (!ok) return
    let cancelled = false
    const wait = (ms: number) => new Promise((r) => setTimeout(r, ms))
    const t = setTimeout(async () => {
      const graph = useStore.getState().graph()
      try {
        const pv = await api.preview(graph)
        if (cancelled) return
        setPreview(pv)
        setProblem(null)
      } catch (e) {
        if (!cancelled) {
          setPreview(null)
          setProblem((e as Error).message)
        }
        return
      }
      if (paid && askedFor !== sig) return // never spend money on its own
      if (running.current) api.stopExperiment(running.current).catch(() => {})
      let id: string
      try {
        id = (await api.firstMove(graph, 5)).id
      } catch (e) {
        if (!cancelled) setProblem((e as Error).message)
        return
      }
      if (cancelled) return
      running.current = id
      if (lastDone.current && lastDone.current.sig !== sig) setBefore(lastDone.current)
      setTried({ sig, status: 'running', n: 5, counts: {}, done: 0, byBrick: {}, picks: {}, previews: {} })
      while (!cancelled) {
        await wait(500)
        let st
        try {
          st = await api.experiment(id)
        } catch {
          continue
        }
        if (cancelled) return
        const r = st.result as unknown as FirstResult
        const now: Tried = {
          sig,
          status: st.status,
          n: r.n ?? 5,
          counts: r.counts ?? {},
          done: st.done,
          error: st.error,
          byBrick: r.by_brick ?? {},
          picks: r.picks ?? {},
          previews: r.previews ?? {},
        }
        setTried(now)
        if (st.status !== 'running') {
          if (st.status === 'done') lastDone.current = now
          running.current = null
          return
        }
      }
    }, 1200)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [sig, ok, paid, askedFor])

  const name = (id: string) => brickName(nodes, kinds, id) ?? 'a brick'
  const counts = tried && tried.sig === sig ? Object.entries(tried.counts).sort((a, b) => b[1] - a[1]) : []
  const top = counts[0]?.[0]
  const stale = !!tried && tried.sig !== sig
  const fresh = tried && !stale && tried.status === 'done' ? tried : null
  const sum = (c: Record<string, number>) => Object.values(c).reduce((a, x) => a + x, 0)
  // the Models the tries reached, most first ('' for tries that ended before any)
  const groups = fresh ? Object.entries(fresh.byBrick).sort((a, b) => sum(b[1]) - sum(a[1])) : []
  const mostReached = groups.find(([b]) => b)?.[0]
  // what the first model is sent: known before any try, unless a model decides which Model it is
  const shown = preview?.brick ? preview : mostReached ? fresh?.previews[mostReached] : undefined
  const total = shown?.parts.reduce((a, p) => a + p.tokens, 0) || 1
  const way = preview ? pathWords(preview.path ?? [], preview.waits, name) : []
  if (preview?.brick && preview.path?.length) way.push(`So the run starts at ${name(preview.brick)}.`)
  const picks = fresh && preview?.waits ? Object.entries(fresh.picks).sort((a, b) => b[1] - a[1]) : []
  const moveRow = (m: string, n: number) => (
    <div key={m} className={`fm-move ${m === top ? 'top' : ''}`}>
      <span className="fm-dots">
        {Array.from({ length: tried?.n ?? 5 }, (_, i) => (
          <span key={i} className={`dot ${i < n ? (m === top ? 'answered' : 'good') : ''}`} />
        ))}
      </span>
      <b>
        {n} of {tried?.n ?? 5}
      </b>{' '}
      {moveWords(m, n)}
    </div>
  )

  return (
    <div className={`firstmove ${open ? '' : 'shut'}`}>
      <button className="fm-head" onClick={() => setOpen(!open)} title={open ? 'Fold away' : 'Open'}>
        <span className="fm-cat">Before you run</span>
        <span className="fm-title">its first move</span>
        <span className="fm-fold">{open ? '–' : '+'}</span>
      </button>
      {open && (
        <div className="fm-body">
          {!ok ? (
            <div className="fm-note">Fix the red bricks first. Then this shows what the model will be sent, and what it does first.</div>
          ) : problem ? (
            <div className="fm-note">{problem}</div>
          ) : !preview ? (
            <div className="fm-note">Looking at your design…</div>
          ) : (
            <>
              {way.length > 0 && <div className="fm-sub fm-way">{way.join(' ')}</div>}
              {picks.length > 0 && (
                <div className="fm-sub">
                  It {preview.waits && nodes.find((x) => x.id === preview.waits)?.data.kind === 'Check' ? 'said' : 'picked'}:{' '}
                  {picks.map(([k, n]) => `${k === 'passed' ? 'pass' : k === 'failed' ? 'fail' : `“${k}”`} ${n} of ${fresh?.n ?? 5}`).join(' · ')}.
                </div>
              )}
              {shown && (
                <>
                  <div className="cbar fm-bar">
                    {shown.parts.map((p, i) => (
                      <span key={i} title={`${p.label}: ≈${fmtTok(p.tokens)} tokens`} style={{ width: `${((p.tokens / total) * 100).toFixed(2)}%`, background: partBg(p.kind) }} />
                    ))}
                  </div>
                  <div className="fm-sub">
                    {preview.brick ? 'Turn 1' : `The first turn of ${name(shown.brick ?? '')}`} sends ≈{fmtTok(shown.est_tokens)} tokens. ≈{fmtTok(shown.every_turn)} of them go again on every turn, before
                    anything happens: the instructions
                    {shown.parts.some((p) => p.kind === 'documents') ? ', the documents' : ''}
                    {shown.tools.length ? ' and the tool descriptions' : ''}.
                  </div>
                </>
              )}
              {paid && askedFor !== sig ? (
                <button className="btn small" onClick={() => setAskedFor(sig)}>
                  Try its first move 5 times (costs money)
                </button>
              ) : !tried || stale || tried.status === 'running' ? (
                <div className="fm-note">
                  Trying its first move{tried && !stale ? `: ${tried.done} of 5` : ''}…
                </div>
              ) : tried.status === 'error' ? (
                <div className="fm-note">It couldn't try: {tried.error}</div>
              ) : (
                <div className="fm-moves">
                  {groups.length > 1
                    ? // the tries went different ways: each Model's first moves under its name
                      groups.map(([b, c]) =>
                        b ? (
                          <div key={b} className="fm-group">
                            <div className="fm-group-head">
                              {cap(name(b))}, {sum(c)} of {tried.n} tries:
                            </div>
                            {Object.entries(c)
                              .sort((x, y) => y[1] - x[1])
                              .map(([m, n]) => moveRow(m, n))}
                          </div>
                        ) : (
                          <div key="ended" className="fm-group-head fm-ended">
                            {sum(c)} of {tried.n} {sum(c) === 1 ? 'try ends' : 'tries end'} before any model is asked.
                          </div>
                        ),
                      )
                    : counts.map(([m, n]) => moveRow(m, n))}
                  {before && top && (
                    <div className="fm-before">
                      Before your last change: {before.counts[top] ?? 0} of {before.n} {moveWords(top, before.counts[top] ?? 0)}
                      {(before.counts[top] ?? 0) === (tried.counts[top] ?? 0) ? '. No change.' : '.'}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}
