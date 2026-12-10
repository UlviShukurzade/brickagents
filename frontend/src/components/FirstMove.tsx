import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type FirstResult, type Preview } from '../api'
import { partBg } from '../player'
import { anyPaid, fmtTok, modelsKey, useStore } from '../store'

/** What a first move is, in plain words: "1 of 5 asks…", "4 of 5 ask…". */
const moveWords = (m: string, n: number) => {
  const s = n === 1 ? 's' : ''
  return m === 'answer' ? `answer${s} straight away` : m === 'wrote the call as text' ? `write${s} a tool call out as text` : `ask${s} for ${m}`
}

type Tried = { sig: string; status: 'running' | 'done' | 'error'; n: number; counts: Record<string, number>; done: number; error?: string | null }

/**
 * Before you run: the canvas answers every edit. A second after you stop changing the design, this shows
 * what the first model will be sent on its first turn (no model needed), and what it does first across
 * five tries (the same tries a run starts with, so an unchanged design comes back from the recording).
 */
export default function FirstMove() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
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
      setTried({ sig, status: 'running', n: 5, counts: {}, done: 0 })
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
        const now: Tried = { sig, status: st.status, n: r.n ?? 5, counts: r.counts ?? {}, done: st.done, error: st.error }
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

  const total = preview?.parts.reduce((a, p) => a + p.tokens, 0) || 1
  const counts = tried && tried.sig === sig ? Object.entries(tried.counts).sort((a, b) => b[1] - a[1]) : []
  const top = counts[0]?.[0]
  const stale = !!tried && tried.sig !== sig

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
              <div className="cbar fm-bar">
                {preview.parts.map((p, i) => (
                  <span key={i} title={`${p.label}: ≈${fmtTok(p.tokens)} tokens`} style={{ width: `${((p.tokens / total) * 100).toFixed(2)}%`, background: partBg(p.kind) }} />
                ))}
              </div>
              <div className="fm-sub">
                Turn 1 sends ≈{fmtTok(preview.est_tokens)} tokens. ≈{fmtTok(preview.every_turn)} of them go again on every turn, before anything happens: the instructions
                {preview.parts.some((p) => p.kind === 'documents') ? ', the documents' : ''}
                {preview.tools.length ? ' and the tool descriptions' : ''}.
              </div>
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
                  {counts.map(([m, n]) => (
                    <div key={m} className={`fm-move ${m === top ? 'top' : ''}`}>
                      <span className="fm-dots">
                        {Array.from({ length: tried.n }, (_, i) => (
                          <span key={i} className={`dot ${i < n ? (m === top ? 'answered' : 'good') : ''}`} />
                        ))}
                      </span>
                      <b>
                        {n} of {tried.n}
                      </b>{' '}
                      {moveWords(m, n)}
                    </div>
                  ))}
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
