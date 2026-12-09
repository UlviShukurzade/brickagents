import { maxDur, selectFrame, useStore } from '../store'
import { Spinner } from './ui'

/** The floating card on the canvas: play the recorded runs, one at a time or ten side by side. */
export default function RunCard() {
  const recordings = useStore((s) => s.recordings)
  const player = useStore((s) => s.player)
  const frame = useStore(selectFrame)
  const designTools = useStore((s) => {
    const model = s.nodes.find((n) => n.data.kind === 'Model')
    if (!model) return ''
    const ids = new Set(s.edges.filter((e) => e.source === model.id && e.sourceHandle === 'tools').map((e) => e.target))
    return s.nodes
      .filter((n) => ids.has(n.id))
      .map((n) => String(n.data.params.name))
      .sort()
      .join(',')
  })
  const brickModel = useStore((s) => String(s.nodes.find((n) => n.data.kind === 'Model')?.data.params.model ?? ''))
  const { setPlayer, selectTurn } = useStore.getState()

  if (recordings === null)
    return (
      <div className="runcard">
        <div className="rc-note">
          <Spinner /> Loading the recorded runs…
        </div>
      </div>
    )
  if (!recordings.length || !frame)
    return (
      <div className="runcard">
        <div className="rc-head">
          <b>No recorded runs</b>
        </div>
        <div className="rc-note">This design has no recordings to play. Running your own design on a model comes next.</div>
      </div>
    )

  const end = maxDur(frame, player.mode)
  const finished = player.clock >= end
  const e = frame.run.end
  const changed = designTools !== [...frame.run.tools].sort().join(',')
  const restart = (patch = {}) => {
    selectTurn(null)
    setPlayer({ clock: 0, playing: true, ...patch })
  }

  return (
    <div className="runcard">
      <div className="rc-head">
        <b>{player.mode === '10' ? `Run ${player.run + 1} of ${frame.runs.length}` : 'One recorded run'}</b>
        <span className="rc-clock">{Math.min(player.clock, end).toFixed(1)} s</span>
      </div>
      {recordings.length > 1 ? (
        <div className="rc-row rc-model">
          <span className="label">Model</span>
          <select value={player.set} onChange={(ev) => restart({ set: Number(ev.target.value), run: 0 })}>
            {recordings.map((r, i) => (
              <option key={r.id} value={i}>
                {r.name}
              </option>
            ))}
          </select>
        </div>
      ) : (
        <div className="rc-note">
          {frame.set.name}, {frame.set.where}
        </div>
      )}
      <div className="rc-controls">
        <button
          className="btn primary small"
          onClick={() => (finished ? restart() : setPlayer({ playing: !player.playing }))}
        >
          {player.playing ? '❚❚ Pause' : finished ? '▶ Again' : '▶ Play'}
        </button>
        <button
          className="btn small"
          title="Jump to the next step"
          onClick={() => {
            const next = frame.run.segs.find((s) => s.end > player.clock + 0.001)
            setPlayer({ playing: false, clock: next ? next.end : frame.run.dur })
          }}
        >
          Next step
        </button>
        <button className="btn small" title="Start again" onClick={() => restart()}>
          ↺
        </button>
      </div>
      <div className="rc-row">
        <span className="label">Speed</span>
        <div className="segmented">
          {[1, 4, 10].map((v) => (
            <button key={v} className={player.speed === v ? 'active' : ''} onClick={() => setPlayer({ speed: v })}>
              {v}×
            </button>
          ))}
        </div>
      </div>
      <div className="rc-row">
        <span className="label">Run it</span>
        <div className="segmented">
          {(['1', '10'] as const).map((m) => (
            <button key={m} className={player.mode === m ? 'active' : ''} onClick={() => restart({ mode: m })}>
              {m === '1' ? '1 run' : `${frame.runs.length} runs`}
            </button>
          ))}
        </div>
      </div>
      <div className="rc-why">
        {frame.now.done ? (
          <>
            <b>
              {e.stop_reason === 'answered' ? 'Stopped because it answered' : e.stop_reason === 'turn_limit' ? 'Stopped at the turn limit' : 'Stopped on an error'}
            </b>{' '}
            after {e.turns} turn{e.turns === 1 ? '' : 's'} and {frame.run.dur.toFixed(1)} s of model time.{' '}
            {e.passed ? (
              <span style={{ color: 'var(--good)' }}>The answer is right.</span>
            ) : (
              <>
                <span style={{ color: 'var(--bad)' }}>Not right:</span> {e.reasons.join('; ')}.
              </>
            )}
          </>
        ) : frame.now.turn ? (
          `Turn ${frame.now.turn}. Each turn the model reads everything again, then decides.`
        ) : (
          'Press play to watch the loop.'
        )}
      </div>
      {brickModel && brickModel !== frame.set.model && (
        <div className="rc-note">
          Recorded with {frame.set.model}. Your Model brick is set to {brickModel}.
        </div>
      )}
      {changed && (
        <div className="rc-note">
          These runs were recorded with the template as it came. You've changed its tools, so the recording may not match your design.
        </div>
      )}
    </div>
  )
}
