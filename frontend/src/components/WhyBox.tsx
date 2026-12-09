import { useEffect, useState } from 'react'
import { api, type Change, type ExperimentState, type ForkSource, type TurnMessage } from '../api'
import { useStore } from '../store'

/** Instructions split into sentences, the same way the backend splits them. */
const sentencesOf = (text: string) =>
  text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean)

const choiceWords = (c: string) => (c === 'answer' ? 'answered straight away' : c === 'wrote the call as text' ? 'wrote the call as text' : `asked for ${c}`)

/** Ten tries as dots: the ones that made the same choice as the run are filled. */
function Dots({ moves, choice }: { moves: { move: string; draw: number }[]; choice: string }) {
  return (
    <span className="why-dots">
      {moves.map((m) => (
        <span key={m.draw} className={`why-dot ${m.move === choice ? 'same' : ''}`} title={`Try ${m.draw}: ${m.move}`} />
      ))}
    </span>
  )
}

function others(moves: { move: string }[], choice: string): string {
  const counts: Record<string, number> = {}
  moves.filter((m) => m.move !== choice).forEach((m) => (counts[m.move] = (counts[m.move] ?? 0) + 1))
  return Object.entries(counts)
    .map(([m, k]) => `${k}× ${m === 'answer' ? 'answered' : m}`)
    .join(', ')
}

/** "Why this tool?": switch one thing off on this turn and ask the turn again, ten times with and ten without. */
export default function WhyBox({ turn, source, instructions, tools }: { turn: number; source: string; instructions: string; tools: string[] }) {
  const [exp, setExp] = useState<ExperimentState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [messages, setMessages] = useState<TurnMessage[] | null>(null)
  const sents = sentencesOf(instructions)

  // follow a running experiment
  useEffect(() => {
    if (!exp || exp.status !== 'running') return
    const t = setInterval(async () => {
      try {
        setExp(await api.experiment(exp.id))
      } catch {
        /* try again */
      }
    }, 500)
    return () => clearInterval(t)
  }, [exp])

  const graph = () => useStore.getState().graph()
  const src = () => JSON.parse(source) as ForkSource
  const start = async (change: Change) => {
    setError(null)
    try {
      const { id } = await api.why({ graph: graph(), source: src(), turn, change, n: 10, ask: true })
      setExp(await api.experiment(id))
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const sweep = async () => {
    setError(null)
    try {
      const { id } = await api.sweep({ graph: graph(), source: src(), turn, n: 5 })
      setExp(await api.experiment(id))
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const loadMessages = async () => {
    try {
      setMessages((await api.turn({ graph: graph(), source: src(), turn })).messages)
    } catch (e) {
      setError((e as Error).message)
    }
  }
  const running = exp?.status === 'running'
  const r = exp?.result

  return (
    <div className="whybox">
      <div className="section-title">Change one thing: does the choice change?</div>
      <p className="small muted" style={{ margin: 0 }}>
        Switch one thing off and this turn is asked again, ten times without it and ten times as it was. Nothing after this turn runs, so only the change can make a difference.
      </p>
      {error && <div className="callout error">{error}</div>}

      {!running && (
        <>
          {sents.length > 0 && (
            <div className="why-group">
              <span className="field-label">A sentence of its instructions</span>
              {sents.map((s, i) => (
                <button key={i} className="why-item" onClick={() => start({ kind: 'sentence', index: i })} title="Switch this sentence off and try 10 times">
                  <span className="why-off">off</span> {s}
                </button>
              ))}
              {sents.length > 1 && (
                <button className="btn small" onClick={sweep} title="Each sentence switched off in turn, 5 tries each">
                  Which sentence matters most?
                </button>
              )}
            </div>
          )}
          {tools.length > 0 && (
            <div className="why-group">
              <span className="field-label">A tool</span>
              {tools.map((t) => (
                <div key={t} className="why-tool">
                  <span className="mono">{t}</span>
                  <button className="btn small ghost" onClick={() => start({ kind: 'tool_description', tool: t })}>
                    without its description
                  </button>
                  <button className="btn small ghost" onClick={() => start({ kind: 'tool', tool: t })}>
                    take it away
                  </button>
                </div>
              ))}
            </div>
          )}
          <div className="why-group">
            <span className="field-label">Something it was sent</span>
            {!messages ? (
              <button className="btn small ghost" onClick={loadMessages}>
                Show what it was sent, to leave one out
              </button>
            ) : (
              messages
                .filter((m) => m.role !== 'assistant')
                .map((m) => (
                  <button key={m.index} className="why-item" onClick={() => start({ kind: 'message', index: m.index, text: '' })}>
                    <span className="why-off">leave out</span> {m.label}: {m.text.slice(0, 90)}
                    {m.text.length > 90 ? '…' : ''}
                  </button>
                ))
            )}
          </div>
        </>
      )}

      {exp && (
        <div className="why-result">
          {running && (
            <div className="small muted">
              Asking again… {exp.done} of {exp.total} tries{' '}
              <button className="linkish" onClick={() => api.stopExperiment(exp.id)}>
                stop
              </button>
              <div className="limitbar">
                <span style={{ width: `${(exp.done / Math.max(1, exp.total)) * 100}%` }} />
              </div>
            </div>
          )}
          {exp.status === 'error' && <div className="callout error">{exp.error}</div>}
          {exp.kind === 'why' && r && (
            <>
              <div className="why-row">
                <span>
                  <b>As it was</b>: {choiceWords(r.choice)} {r.control.filter((m) => m.move === r.choice).length} of {r.control.length}
                </span>
                <Dots moves={r.control} choice={r.choice} />
              </div>
              <div className="why-row">
                <span>
                  <b>{r.change_words.replace(/^./, (c) => c.toUpperCase())}</b>: {r.changed.filter((m) => m.move === r.choice).length} of {r.changed.length}
                  {others(r.changed, r.choice) && <span className="muted"> (instead: {others(r.changed, r.choice)})</span>}
                </span>
                <Dots moves={r.changed} choice={r.choice} />
              </div>
              {r.verdict && <div className={`why-verdict ${r.verdict.level}`}>{r.verdict.words}</div>}
              {r.reason && (
                <div className="why-says">
                  <span className="k">What it says (a claim, not the cause)</span>
                  {r.reason}
                </div>
              )}
              {r.verdict && r.reason && (
                <p className="small muted" style={{ margin: 0 }}>
                  Compare the two: the tries show what actually changes the choice. What a model says about its reasons isn't always why it did it.
                </p>
              )}
            </>
          )}
          {exp.kind === 'sweep' && r && (
            <>
              <div className="small muted">
                As it was: {choiceWords(r.choice)} {r.control ?? '…'} of {r.n}. Each sentence switched off, {r.n} tries each, most effect first:
              </div>
              {r.rows.map((row) => (
                <div key={row.index} className="sweep-row">
                  <div className="sweep-bar">
                    <span style={{ width: `${(row.changed / r.n) * 100}%` }} />
                  </div>
                  <span className="small">
                    {row.changed}/{r.n} <span className="muted">without “{row.sentence}”</span> <span className={`why-tag ${row.level}`}>{row.level === 'clear' ? 'clear change' : row.level === 'maybe' ? 'maybe' : ''}</span>
                  </span>
                </div>
              ))}
              {exp.status === 'done' && (
                <p className="small muted" style={{ margin: 0 }}>
                  Five tries each is a quick look. Click a sentence above to check it properly with ten.
                </p>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}
