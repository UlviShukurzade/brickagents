import { useMemo } from 'react'
import { designDiff, dotClass, fromFlow, selectFrame, useStore, fmtTok, type Live } from '../store'
import { moveLabel, partsScaled, prep, summarySentence, treeOf, type ModelSeg, type Run, type TreeNode } from '../player'
import { Bar } from './BrickNode'

/** Under the canvas: the run turn by turn, or ten runs as a tree that splits where they differ. */
export default function RunsPanel() {
  const frame = useStore(selectFrame)
  const mode = useStore((s) => s.player.mode)
  const runIdx = useStore((s) => s.player.run)
  const selTurn = useStore((s) => s.selTurn)
  const raceA = useStore((s) => s.raceA)
  const names = useStore((s) => s.nodes.map((n) => `${n.id}\n${n.data.kind === 'Specialist' ? n.data.params.name : ''}`).join('\t'))
  const { setPlayer, selectTurn } = useStore.getState()

  if (!frame)
    return (
      <section className="runs-panel">
        <div className="runs-head">
          <span className="summary" style={{ color: 'var(--faint)' }}>
            Each turn of a run shows up here.
          </span>
        </div>
      </section>
    )

  const { run, runs, clock, now } = frame
  if (frame.live && raceA) return <RaceView a={raceA} b={runs} cur={runIdx} onPick={(i) => setPlayer({ run: i, clock: runs[i].dur, playing: true })} />
  // watch another run: jump to where it has got to, and follow it if it's still going
  const pick = (i: number) => setPlayer({ run: i, clock: runs[i].dur, playing: true })
  return (
    <section className="runs-panel">
      <div className="runs-head">
        <span className="summary">
          {mode === '10'
            ? summarySentence(runs, frame.treeClock, run.tools)
            : run.segs.some((s) => s.kind === 'model' && s.start <= clock)
              ? `${frame.live ? 'Your run' : 'One run'}, turn by turn. Click a turn to see exactly what the model was sent.`
              : 'Each turn appears here as it happens.'}
        </span>
        {mode === '10' && (
          <div className="runpick">
            <span className="small muted">Show run</span>
            {runs.map((r, i) => (
              <span
                key={i}
                title={`Run ${i + 1}`}
                className={`dot ${dotClass(r, frame.live ? r.finished : clock >= r.dur)} ${i === runIdx ? 'cur' : ''}`}
                onClick={() => pick(i)}
              />
            ))}
          </div>
        )}
      </div>
      <div className="runs-body">
        {mode === '10' ? (
          <Tree runs={runs} clock={frame.treeClock} cur={runIdx} onPick={pick} />
        ) : (
          <div className="strip">
            {run.segs
              .filter((s): s is ModelSeg => s.kind === 'model' && s.start <= clock)
              .map((s) => {
                const { total, parts } = partsScaled(s)
                const live = !now.done && now.active === s
                const did = s.pending ? null : s.end <= clock || now.done ? moveLabel(s) : null
                return (
                  <button
                    key={s.turn}
                    className={`turn-chip ${live ? 'now' : ''} ${selTurn === s.turn ? 'sel' : ''} ${s.replayed ? 'replayed' : ''} ${s.parent ? 'inner' : ''}`}
                    onClick={() => selectTurn(s.turn)}
                  >
                    <div className="t">
                      <span>
                        Turn {s.turn}
                        {s.parent && <span className="chip-who"> · {specialistName(names, s.brick)}</span>}
                        {s.purpose && <span className="chip-who"> · {s.purpose === 'route' ? 'Router' : 'Check'}</span>}
                      </span>
                      <span>{s.replayed ? 'as before' : `${(s.end - s.start).toFixed(1)} s`}</span>
                    </div>
                    <div className="what">
                      {!did
                        ? s.pending && s.fin.text
                          ? 'Writing…'
                          : 'Thinking…'
                        : s.purpose
                          ? `${s.purpose === 'route' ? 'Picks' : 'Judges'}: “${s.fin.text.slice(0, 24)}”`
                          : did === 'answer'
                            ? 'Answers'
                            : `→ ${did}`}
                    </div>
                    <Bar parts={parts} total={total} />
                    <div className="t" style={{ marginTop: 3 }}>
                      <span>read ≈{fmtTok(total)} tokens</span>
                    </div>
                  </button>
                )
              })}
          </div>
        )}
      </div>
    </section>
  )
}

/** A specialist's name, from "id\nname" pairs (plain strings from the store). */
const specialistName = (names: string, brick: string | null) =>
  names
    .split('\t')
    .map((x) => x.split('\n'))
    .find(([id]) => id === brick)?.[1] || 'specialist'

/** A against B: the same tries of two designs, side by side, with what differs between them. */
function RaceView({ a, b, cur, onPick }: { a: Live; b: Run[]; cur: number; onPick: (i: number) => void }) {
  const pinned = useStore((s) => s.pinned)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const kinds = useStore((s) => s.kinds)
  const runsA = a.runs.map((r) => prep(r.events, r.draw, r.status === 'done' ? undefined : { partial: r.partial, now: r.now }))
  const diff = useMemo(() => (pinned ? designDiff(pinned.graph, fromFlow(nodes, edges), kinds) : []), [pinned, nodes, edges, kinds])
  const tools = b[0]?.tools ?? []
  const score = (runs: Run[]) => {
    const fin = runs.filter((r) => r.finished)
    const right = fin.filter((r) => r.end.passed === true).length
    return fin.some((r) => r.end.passed != null) ? `${right} of ${runs.length} right` : `${fin.filter((r) => r.end.stop_reason === 'answered').length} of ${runs.length} answered`
  }
  return (
    <section className="runs-panel">
      <div className="runs-head">
        <span className="summary">
          <b>Race:</b> A {score(runsA)}, B {score(b)}. <span className="muted">B is A with {diff.length ? diff.join('; ') : 'no changes'}.</span>
        </span>
      </div>
      <div className="race-cols">
        <div className="race-col">
          <div className="race-name a">A, pinned</div>
          <div className="small muted">{summarySentence(runsA, Infinity, tools)}</div>
          <Tree runs={runsA} clock={Infinity} cur={-1} onPick={() => {}} />
        </div>
        <div className="race-col">
          <div className="race-name b">B, what's on the canvas</div>
          <div className="small muted">{summarySentence(b, Infinity, tools)}</div>
          <Tree runs={b} clock={Infinity} cur={cur} onPick={onPick} />
        </div>
      </div>
    </section>
  )
}

function Tree({ runs, clock, cur, onPick }: { runs: Run[]; clock: number; cur: number; onPick: (i: number) => void }) {
  const root = treeOf(runs, clock)
  let leaf = 0
  const lay = (n: TreeNode) => {
    if (!n.children.length) {
      n.y = leaf++
      return
    }
    n.children.sort((a, b) => b.runs.length - a.runs.length).forEach(lay)
    n.y = n.children.reduce((s, x) => s + (x.y ?? 0), 0) / n.children.length
  }
  lay(root)
  const X = (d: number) => 18 + d * 175
  const Y = (y: number) => 18 + y * 34
  const edges: React.ReactNode[] = []
  const nodes: React.ReactNode[] = []
  let maxDepth = 0
  const walk = (n: TreeNode) =>
    n.children.forEach((ch) => {
      maxDepth = Math.max(maxDepth, ch.depth)
      const x1 = X(n.depth) + (n.depth ? 120 : 26)
      const y1 = Y(n.y ?? 0)
      const x2 = X(ch.depth)
      const y2 = Y(ch.y ?? 0)
      const k = ch.runs.length
      const isCur = ch.runs.includes(cur)
      const key = `${ch.depth}-${ch.label}-${ch.runs[0]}`
      edges.push(
        <path
          key={key}
          className={`edge ${ch.label === 'answer' ? 'answer' : ''} ${isCur ? 'cur' : ''}`}
          strokeWidth={1.5 + k * 1.6}
          d={`M${x1},${y1} C${x1 + 30},${y1} ${x2 - 30},${y2} ${x2},${y2}`}
        />,
      )
      const mn = Math.min(...ch.ns)
      const mx = Math.max(...ch.ns)
      const times = mx > 1 ? ` ×${mn === mx ? mn : `${mn}–${mx}`}` : ''
      const name = ch.label === 'answer' ? 'answers' : ch.label
      nodes.push(
        <g key={key} className="node" onClick={() => onPick(isCur ? cur : ch.runs[0])}>
          <text x={x2 + 6} y={y2 + 4} fontFamily={ch.label === 'answer' ? undefined : 'ui-monospace, Menlo, monospace'}>
            {name}
            {times}
          </text>
          <text className="count" x={x2 + 6} y={y2 - 8}>
            {k} run{k > 1 ? 's' : ''}
          </text>
        </g>,
      )
      if (ch.ends) {
        const dx = x2 + 10 + (name.length + times.length) * 7.4
        ch.ends.forEach((i, j) =>
          nodes.push(
            <circle
              key={`end-${i}`}
              className="node"
              cx={dx + j * 15}
              cy={y2}
              r={5.5}
              fill={({ good: '#45c486', bad: '#ff5f5f', answered: '#8b6cff', broke: 'transparent', '': '#5d6578' } as Record<string, string>)[dotClass(runs[i], true)]}
              stroke={i === cur ? '#8b6cff' : dotClass(runs[i], true) === 'broke' ? '#ff5f5f' : undefined}
              strokeWidth={i === cur ? 2.5 : dotClass(runs[i], true) === 'broke' ? 1.5 : undefined}
              onClick={() => onPick(i)}
            >
              <title>
                Run {i + 1}: {runs[i].end.passed === true ? 'right' : runs[i].end.passed === false ? 'not right' : runs[i].end.stop_reason}
              </title>
            </circle>,
          ),
        )
      }
      walk(ch)
    })
  walk(root)
  return (
    <svg className="tree" width={X(maxDepth) + 380} height={Math.max(1, leaf) * 34 + 10}>
      {edges}
      <text x={0} y={Y(root.y ?? 0) + 4} fill="#8a92a6">
        task
      </text>
      {nodes}
    </svg>
  )
}
