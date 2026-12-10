import { useMemo, useState } from 'react'
import type { RunEvent } from '../events'
import { argsText, stopWords, turnsBefore } from '../player'
import { anyPaid, designDiff, fromFlow, maxDur, modelProblem, modelsKey, selectFrame, startText, useStore } from '../store'
import { TestEditor } from './TestTab'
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

/** The Task's words (or a Conversation's messages, one per line), editable here too. */
function TaskBox() {
  const task = useStore((s) => s.nodes.find((n) => n.data.kind === 'Task' || n.data.kind === 'Conversation'))
  const update = useStore((s) => s.updateParams)
  const chat = task?.data.kind === 'Conversation'
  const key = chat ? 'messages' : 'task'
  const text = String(task?.data.params[key] ?? '')
  const [draft, setDraft] = useState(text)
  const [prev, setPrev] = useState(text)
  if (prev !== text) {
    setPrev(text)
    setDraft(text)
  }
  if (!task) return <div className="rc-note">Add a Task or a Conversation: it holds what you ask the agent.</div>
  return (
    <textarea
      className="plain rc-task"
      rows={chat ? 4 : 3}
      value={draft}
      placeholder={chat ? 'What the person says, one message per line' : 'What should the agent do?'}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => draft !== text && update(task.id, { [key]: draft })}
    />
  )
}

function LivePanel() {
  const live = useStore((s) => s.live)
  const frame = useStore(selectFrame)
  const analysis = useStore((s) => s.analysis)
  const models = useStore((s) => s.models)
  const dryRun = useStore((s) => s.dryRun)
  const runCount = useStore((s) => s.runCount)
  const watched = useStore((s) => s.player.run)
  // plain strings from the store: a new object on every read would make React re-render forever
  const modelKey = useStore((s) => {
    const m = s.nodes.find((n) => n.id === (frame?.fallback.model ?? '')) ?? s.nodes.find((n) => n.data.kind === 'Model')
    return m ? `${m.data.params.provider}\n${m.data.params.model}` : ''
  })
  const checkWords = useStore((s) => {
    const task = startText(s.nodes)
    const c = s.project?.checks
    return c ? (c.task === task ? c.words : 'changed') : ''
  })
  const [paidOk, setPaidOk] = useState(false)
  const testTryAll = useStore((s) => s.testTry)
  const selTurn = useStore((s) => s.selTurn)
  const task = useStore((s) => startText(s.nodes))
  const { runLive, stopLive, answerLive, setPlayer } = useStore.getState()

  const model = modelKey ? { provider: modelKey.split('\n')[0], name: modelKey.split('\n')[1] } : null
  const where = model && models?.[model.provider]
  const missing = model && where?.ok && model.provider === 'lmstudio' && where.models.length && !where.models.includes(model.name)
  // every model in the design is checked, specialists too
  const allModels = useStore(modelsKey)
  const paid = anyPaid(allModels)
  const blocked = !model
    ? 'Add a Model brick to run it.'
    : analysis && !analysis.ok
      ? `Fix the red bricks first. ${analysis.issues[0] ?? ''}`
      : modelProblem(allModels, models, paidOk, runCount)
  const running = !!live && live.status !== 'done'
  const runs = live?.runs ?? []
  // a test's tries, opened from the Test tab: the note follows the one you're watching
  const testTry = testTryAll && live?.id === `test-${testTryAll.test.id}` ? testTryAll : null
  const watchedTry = testTry?.result.runs.find((r) => r.run_id === runs[watched]?.id) ?? null
  const counts = { done: runs.filter((r) => r.status === 'done').length, running: runs.filter((r) => r.status === 'running').length, waiting: runs.filter((r) => r.status === 'waiting').length, queued: runs.filter((r) => r.status === 'queued').length }
  const me = runs[watched]
  const events = me?.events ?? []
  const dry = events.filter((e) => e.type === 'tool_called' && e.dry)
  const error = events.find((e) => e.type === 'error')
  const allCached = !running && runs.length > 0 && runs.every((r) => r.events.filter((e) => e.type === 'model_call_finished').every((e) => e.type === 'model_call_finished' && e.cached))
  const someCalls = runs.some((r) => r.events.some((e) => e.type === 'model_call_finished'))
  const start = runs[0]?.events[0]
  const forkFrom = start?.type === 'run_started' ? start.from_turn : undefined
  const forkEdits = start?.type === 'run_started' ? (start.edits?.length ?? 0) : 0
  const before = frame?.live ? turnsBefore(frame.run, frame.clock) : 0 // in a Conversation, the limit is per message
  const turns = frame?.live ? frame.now.turn - before : 0
  const maxTurns = frame?.live ? frame.run.maxTurns : 8
  const end = frame?.live ? frame.run.end : null

  return (
    <>
      <TaskBox />
      {testTry ? (
        <div className="callout info rc-test">
          <div>
            <b>From the test “{testTry.test.name}”</b>
            {watchedTry && (
              <>
                , try {watchedTry.draw}. {watchedTry.passed ? 'It was right.' : watchedTry.why}
                {watchedTry.turn ? ` It went wrong at turn ${watchedTry.turn}${selTurn === watchedTry.turn ? ', open on the right' : ''}.` : ''}
              </>
            )}
          </div>
          {testTry.test.task !== task && <div className="muted">Its task: “{testTry.test.task}”. Running from here uses the task on the canvas.</div>}
          <button className="btn small" onClick={() => useStore.getState().setTab('test')}>
            ← Back to the tests
          </button>
        </div>
      ) : forkEdits > 0 ? (
        <div className="rc-note">You changed what the model was sent, so nothing says right or wrong: the template's check was written for the original.</div>
      ) : checkWords === 'changed' ? (
        <div className="rc-note">You changed the task, so nothing says right or wrong: the template's check was for its own task.</div>
      ) : checkWords ? (
        <div className="rc-note">{checkWords}</div>
      ) : null}
      {model && (
        <div className="rc-model-line">
          <span className={`dot ${where ? (where.ok && !missing ? 'good' : 'bad') : ''}`} />
          <span className="mono">{model.name}</span>
          <span className="muted"> · {model.provider === 'lmstudio' ? 'LM Studio' : model.provider}</span>
        </div>
      )}
      <div className="rc-row">
        <span className="label">Runs</span>
        <div className="segmented">
          {[1, 10].map((n) => (
            <button key={n} className={runCount === n ? 'active' : ''} onClick={() => useStore.setState({ runCount: n })} disabled={running}>
              {n === 1 ? 'Once' : `${n} tries`}
            </button>
          ))}
        </div>
      </div>
      <label className="rc-row" title="Tools marked 'Changes things' (like sending a message) are faked: the call is recorded, nothing happens.">
        <span className="label">Fake tools that change things</span>
        <button className={`toggle ${dryRun ? 'on' : ''}`} onClick={() => useStore.setState({ dryRun: !dryRun })} role="switch" aria-checked={dryRun}>
          <span />
        </button>
      </label>
      {paid && (
        <label className="rc-row">
          <span className="label">I know this costs money</span>
          <input type="checkbox" checked={paidOk} onChange={(e) => setPaidOk(e.target.checked)} />
        </label>
      )}
      <div className="rc-controls">
        {running ? (
          <button className="btn danger small" onClick={stopLive}>
            ■ Stop
          </button>
        ) : (
          <button className="btn primary small" onClick={() => runLive(false)} disabled={!!blocked}>
            ▶ {runCount === 1 ? 'Run' : `Run ${runCount}`}
          </button>
        )}
        {live && !running && (
          <button className="btn small" onClick={() => runLive(true)} disabled={!!blocked} title="Different tries: the model answers afresh instead of the same tries coming back">
            New tries
          </button>
        )}
        {live && !running && (
          <button className="btn small" onClick={() => setPlayer({ clock: 0, playing: true })} title="Play the run you're watching again from the start">
            ↺
          </button>
        )}
      </div>
      {blocked && !running && <div className="rc-note rc-block">{blocked}</div>}
      {!blocked && <RaceBlock running={running} />}
      {live && runs.length > 1 && (
        <div className="rc-note">
          {counts.done} of {runs.length} finished
          {counts.running ? ` · ${counts.running} running` : ''}
          {counts.queued ? ` · ${counts.queued} waiting their turn` : ''}
          {counts.waiting ? ` · ${counts.waiting} waiting for you` : ''}. You're watching run {watched + 1}; click a dot under the canvas to watch another.
        </div>
      )}
      {forkFrom && (
        <div className="rc-note">
          Run again from turn {forkFrom}
          {forkEdits ? ` with ${forkEdits} change${forkEdits > 1 ? 's' : ''}` : ''}. The turns before it came back as they were.
        </div>
      )}
      {allCached && someCalls && (
        <div className="rc-note">
          These are the same tries as last time: nothing in the design changed, so they came back from the recording, with no model calls. Press New tries for fresh
          ones.
        </div>
      )}
      {me && me.status !== 'queued' && (
        <div className="rc-bars">
          <div className="rc-bar-row">
            <span>{before ? 'Turns, this message' : 'Turns'}</span>
            <div className="limitbar">
              <span style={{ width: `${Math.min(100, (turns / maxTurns) * 100)}%` }} />
            </div>
            <b>
              {turns} of {maxTurns}
            </b>
          </div>
          <div className="rc-bar-row">
            <span>Time</span>
            <span className="muted small">{(frame?.live ? Math.min(frame.clock, frame.run.dur) : me.now).toFixed(1)} s</span>
            <span className="muted small">{me.status === 'done' ? (paid ? 'paid' : 'free, on this computer') : <Spinner />}</span>
          </div>
        </div>
      )}
      {counts.waiting > 0 && (
        <div className="callout warn rc-human">
          <b>
            {counts.waiting === 1 ? 'A run is' : `${counts.waiting} runs are`} waiting for your OK at the Human check
          </b>
          <div className="rc-show">{(frame?.now.active.kind === 'waiting' && frame.now.active.show) || 'Approve to let them go on.'}</div>
          <div className="rc-controls">
            <button className="btn small primary" onClick={() => answerLive(true)}>
              Approve{counts.waiting > 1 ? ' all' : ''}
            </button>
            <button className="btn small" onClick={() => answerLive(false)}>
              Say no{counts.waiting > 1 ? ' to all' : ''}
            </button>
          </div>
        </div>
      )}
      {end && frame?.now.done && (
        <div className="rc-why">
          <b>Run {watched + 1} stopped because {stopWords(end)}</b> after {end.turns} turn{end.turns === 1 ? '' : 's'}.{' '}
          {end.passed === true && <span style={{ color: 'var(--good)' }}>The answer is right.</span>}
          {end.passed === false && (
            <>
              <span style={{ color: 'var(--bad)' }}>Not right:</span> {end.reasons.join('; ')}.
            </>
          )}
          {error && error.type === 'error' && (
            <div className="rc-note" style={{ color: '#ffc2c2' }}>
              {error.message}
            </div>
          )}
          {!testTry && <SaveAsTest events={events} />}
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
      {!live && !blocked && (
        <div className="rc-note">Runs your design on this model, live, {runCount === 1 ? 'once' : `${runCount} times`}. Each try can go a different way.</div>
      )}
    </>
  )
}

/** Keep this run's task, and what a right run looks like, as a test for the Test tab. */
function SaveAsTest({ events }: { events: RunEvent[] }) {
  const [open, setOpen] = useState(false)
  const checks = useStore((s) => s.project?.checks)
  const start = events.find((e) => e.type === 'run_started')
  const end = events.find((e) => e.type === 'run_finished')
  if (!start || start.type !== 'run_started' || !end || end.type !== 'run_finished') return null
  const task = start.task_text ?? ''
  const own = checks && checks.task === task ? checks.expect : null
  // the tools it used are a good guess at what a right run uses, when it answered
  const used = [...new Set(events.flatMap((e) => (e.type === 'tool_called' && !e.parent && e.valid !== false ? [e.name] : [])))]
  return (
    <>
      <button className="btn small rc-save-test" onClick={() => setOpen(true)} title="Run this task 10 times on the Test tab, and see how often it's right">
        Save as a test
      </button>
      {open && (
        <TestEditor
          initial={{ name: task.length > 60 ? task.slice(0, 59) + '…' : task, task, checks: own ?? { must_call: end.stop_reason === 'answered' ? used : [] } }}
          answer={end.answer}
          onClose={() => setOpen(false)}
        />
      )}
    </>
  )
}

/** Pin the design as A, change something, and race the two on the same tries. */
function RaceBlock({ running }: { running: boolean }) {
  const pinned = useStore((s) => s.pinned)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const kinds = useStore((s) => s.kinds)
  const racing = useStore((s) => !!s.raceA)
  const runCount = useStore((s) => s.runCount)
  const { pinA, unpin, runRace } = useStore.getState()
  const diff = useMemo(() => (pinned ? designDiff(pinned.graph, fromFlow(nodes, edges), kinds) : []), [pinned, nodes, edges, kinds])
  if (!pinned)
    return (
      <div className="rc-race">
        <button className="btn small ghost" onClick={pinA} disabled={running} title="Keep this design as A, change something, then race the two on the same tries">
          Pin this design as A
        </button>
      </div>
    )
  return (
    <div className="rc-race">
      <span className="label">
        A is pinned.{' '}
        {diff.length ? `Since then (this is B):` : 'Nothing has changed since. Change something, then race A against it.'}
      </span>
      {diff.length > 0 && (
        <ul className="rc-diff">
          {diff.slice(0, 4).map((d) => (
            <li key={d}>{d}</li>
          ))}
          {diff.length > 4 && <li>and {diff.length - 4} more</li>}
        </ul>
      )}
      <div className="rc-controls">
        <button className="btn small" onClick={runRace} disabled={running || !diff.length} title={`A and B, ${runCount} tries each, on the same draws`}>
          {racing ? 'Race again' : 'Race A against B'}
        </button>
        <button className="btn small ghost" onClick={unpin} disabled={running}>
          Unpin
        </button>
      </div>
    </div>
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
            <SaveAsTest events={set.runs[Math.min(player.run, set.runs.length - 1)]?.events ?? []} />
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
