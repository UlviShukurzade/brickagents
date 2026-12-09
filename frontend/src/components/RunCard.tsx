import { useState } from 'react'
import { argsText, stopWords } from '../player'
import { maxDur, selectFrame, useStore } from '../store'
import { Spinner } from './ui'

/** The floating card on the canvas: run your design live, or play the template's recordings. */
export default function RunCard() {
  const source = useStore((s) => s.source)
  const hasRecordings = useStore((s) => !!s.recordings?.length)
  const setSource = useStore((s) => s.setSource)
  return (
    <div className="runcard">
      <div className="segmented rc-source">
        <button className={source === 'live' ? 'active' : ''} onClick={() => setSource('live')}>
          Run it live
        </button>
        <button className={source === 'recorded' ? 'active' : ''} onClick={() => setSource('recorded')} disabled={!hasRecordings} title={hasRecordings ? '' : 'This design has no recordings'}>
          Recorded runs
        </button>
      </div>
      {source === 'live' ? <LivePanel /> : <RecordedPanel />}
    </div>
  )
}

/** The Task brick's words, editable here too. */
function TaskBox() {
  const task = useStore((s) => s.nodes.find((n) => n.data.kind === 'Task'))
  const update = useStore((s) => s.updateParams)
  const text = String(task?.data.params.task ?? '')
  const [draft, setDraft] = useState(text)
  const [prev, setPrev] = useState(text)
  if (prev !== text) {
    setPrev(text)
    setDraft(text)
  }
  if (!task) return <div className="rc-note">Add a Task brick: it holds what you ask the agent.</div>
  return (
    <textarea
      className="plain rc-task"
      rows={3}
      value={draft}
      placeholder="What should the agent do?"
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => draft !== text && update(task.id, { task: draft })}
    />
  )
}

function LivePanel() {
  const live = useStore((s) => s.live)
  const frame = useStore(selectFrame)
  const analysis = useStore((s) => s.analysis)
  const models = useStore((s) => s.models)
  const dryRun = useStore((s) => s.dryRun)
  // plain strings from the store: a new object on every read would make React re-render forever
  const modelKey = useStore((s) => {
    const m = s.nodes.find((n) => n.id === (frame?.fallback.model ?? '')) ?? s.nodes.find((n) => n.data.kind === 'Model')
    return m ? `${m.data.params.provider}\n${m.data.params.model}` : ''
  })
  const model = modelKey ? { provider: modelKey.split('\n')[0], name: modelKey.split('\n')[1] } : null
  const { runLive, stopLive, answerLive, setPlayer } = useStore.getState()

  const where = model && models?.[model.provider]
  const missing = model && where?.ok && model.provider === 'lmstudio' && where.models.length && !where.models.includes(model.name)
  const blocked = !model
    ? 'Add a Model brick to run it.'
    : analysis && !analysis.ok
      ? `Fix the red bricks first. ${analysis.issues[0] ?? ''}`
      : where && !where.ok
        ? where.help
        : missing
          ? `LM Studio doesn't have ${model.name}. In the Model brick, pick one it has: ${where!.models.join(', ')}.`
          : null
  const running = !!live && live.status !== 'done'
  const end = frame?.live ? frame.run.end : null
  const dry = (live?.events ?? []).filter((e) => e.type === 'tool_called' && e.dry)
  const error = (live?.events ?? []).find((e) => e.type === 'error')
  const turns = frame?.live ? frame.now.turn : 0
  const maxTurns = frame?.live ? frame.run.maxTurns : 8

  return (
    <>
      <TaskBox />
      {model && (
        <div className="rc-model-line">
          <span className={`dot ${where ? (where.ok && !missing ? 'good' : 'bad') : ''}`} />
          <span className="mono">{model.name}</span>
          <span className="muted"> · {model.provider === 'lmstudio' ? 'LM Studio' : model.provider}</span>
        </div>
      )}
      <label className="rc-row" title="Tools marked 'Changes things' (like sending a message) are faked: the call is recorded, nothing happens.">
        <span className="label">Fake tools that change things</span>
        <button className={`toggle ${dryRun ? 'on' : ''}`} onClick={() => useStore.setState({ dryRun: !dryRun })} role="switch" aria-checked={dryRun}>
          <span />
        </button>
      </label>
      <div className="rc-controls">
        {running ? (
          <button className="btn danger small" onClick={stopLive}>
            ■ Stop
          </button>
        ) : (
          <button className="btn primary small" onClick={runLive} disabled={!!blocked}>
            ▶ {live ? 'Run again' : 'Run'}
          </button>
        )}
        {live && !running && (
          <button className="btn small" onClick={() => setPlayer({ clock: 0, playing: true })} title="Play this run again from the start">
            ↺ Watch again
          </button>
        )}
      </div>
      {blocked && !running && <div className="rc-note rc-block">{blocked}</div>}
      {live && (
        <div className="rc-bars">
          <div className="rc-bar-row">
            <span>Turns</span>
            <div className="limitbar">
              <span style={{ width: `${Math.min(100, (turns / maxTurns) * 100)}%` }} />
            </div>
            <b>
              {turns} of {maxTurns}
            </b>
          </div>
          <div className="rc-bar-row">
            <span>Time</span>
            <span className="muted small">{(frame?.live ? Math.min(frame.clock, frame.run.dur) : live.now).toFixed(1)} s</span>
            <span className="muted small">{running ? <Spinner /> : 'free, on this computer'}</span>
          </div>
        </div>
      )}
      {live?.status === 'waiting' && (
        <div className="callout warn rc-human">
          <b>The Human check wants your OK</b>
          <div className="rc-show">{(frame?.now.active.kind === 'waiting' && frame.now.active.show) || 'Approve to let the run go on.'}</div>
          <div className="rc-controls">
            <button className="btn small primary" onClick={() => answerLive(true)}>
              Approve
            </button>
            <button className="btn small" onClick={() => answerLive(false)}>
              Say no
            </button>
          </div>
        </div>
      )}
      {end && frame?.now.done && (
        <div className="rc-why">
          <b>Stopped because {stopWords(end)}</b> after {end.turns} turn{end.turns === 1 ? '' : 's'}.
          {error && error.type === 'error' && <div className="rc-note" style={{ color: '#ffc2c2' }}>{error.message}</div>}
        </div>
      )}
      {dry.length > 0 && (
        <div className="rc-would">
          <span className="label">Would have done (faked)</span>
          {dry.map((e) =>
            e.type === 'tool_called' ? (
              <div key={e.seq} className="mono small">
                {e.name}({argsText(e.arguments)})
              </div>
            ) : null,
          )}
        </div>
      )}
      {!live && !blocked && <div className="rc-note">Runs your design on this model, live. Each run is a fresh try, so two runs can go different ways.</div>}
    </>
  )
}

function RecordedPanel() {
  const recordings = useStore((s) => s.recordings)
  const player = useStore((s) => s.player)
  const frame = useStore(selectFrame)
  const brickModel = useStore((s) => String(s.nodes.find((n) => n.data.kind === 'Model')?.data.params.model ?? ''))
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
  const { setPlayer, selectTurn } = useStore.getState()

  if (recordings === null)
    return (
      <div className="rc-note">
        <Spinner /> Loading the recorded runs…
      </div>
    )
  if (!recordings.length || !frame) return <div className="rc-note">This design has no recordings to play.</div>

  const set = recordings[player.set]
  const end = maxDur(frame, player.mode)
  const finished = player.clock >= end
  const e = frame.run.end
  const changed = designTools !== [...frame.run.tools].sort().join(',')
  const restart = (patch = {}) => {
    selectTurn(null)
    setPlayer({ clock: 0, playing: true, ...patch })
  }

  return (
    <>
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
          {set.name}, {set.where}
        </div>
      )}
      <div className="rc-controls">
        <button className="btn primary small" onClick={() => (finished ? restart() : setPlayer({ playing: !player.playing }))}>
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
            <b>Stopped because {stopWords(e)}</b> after {e.turns} turn{e.turns === 1 ? '' : 's'} and {frame.run.dur.toFixed(1)} s of model time.{' '}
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
      {brickModel && brickModel !== set.model && (
        <div className="rc-note">
          Recorded with {set.model}. Your Model brick is set to {brickModel}.
        </div>
      )}
      {changed && (
        <div className="rc-note">These runs were recorded with the template as it came. You've changed its tools, so the recording may not match your design.</div>
      )}
    </>
  )
}
