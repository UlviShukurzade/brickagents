import { useState } from 'react'
import type { FailGroup, Test, TestChecks, TestResult, TestTry } from '../api'
import { anyPaid, brickName, modelProblem, modelsKey, startText, useStore } from '../store'
import { Field, Modal, Spinner } from './ui'

/** The checks in plain words, like the backend's describe(). */
function checksWords(c: TestChecks): string {
  const bits: string[] = []
  if (c.contains_any?.length) bits.push(`the answer contains ${c.contains_any.map((w) => `“${w}”`).join(' or ')}`)
  if (c.exact) bits.push(`the answer is exactly “${c.exact}”`)
  if (c.must_call?.length) bits.push(`it uses ${c.must_call.join(' and ')}`)
  if (c.must_not_call?.length) bits.push(`it doesn't use ${c.must_not_call.join(' or ')}`)
  if (c.max_turns) bits.push(`it takes at most ${c.max_turns} turns`)
  return bits.length ? `Right if ${bits.join(' and ')}.` : ''
}

const tryClass = (r: TestTry) =>
  r.status !== 'done' ? (r.status === 'queued' ? 'queued' : 'pending') : r.passed === true ? 'good' : r.passed === false ? 'bad' : r.group === 'broke' ? 'broke' : ''

const GROUP_HELP: Record<FailGroup, string> = {
  broke: "The run itself broke, so it's neither right nor wrong. Usually the model server, not the design.",
  looped: 'It asked for the same thing with the same inputs again and again.',
  limit: 'It ran out of turns, or took more turns than the test allows.',
  wrong_tool: "It used a tool the test says it shouldn't, or never the one it should.",
  bad_input: "It asked for the right tool, but with inputs the tool doesn't take, so the tool never ran.",
  no_tool: 'The test wanted a tool, and it answered without one, or wrote the call out as text instead of making it.',
  wrong_answer: "It finished, but the answer isn't what the test wants.",
}

/** The tools the design's models can ask for, by name (specialists too): plain strings, joined. */
const toolNamesKey = (s: ReturnType<typeof useStore.getState>) =>
  s.nodes
    .filter((n) => n.data.kind === 'Tool' || n.data.kind === 'Specialist')
    .map((n) => String(n.data.params.name))
    .filter(Boolean)
    .join('\n')

/** Make or change a test: a task, and what a right run looks like. */
export function TestEditor({ initial, answer, onClose }: { initial: Omit<Test, 'id'> & { id?: string }; answer?: string | null; onClose: () => void }) {
  const toolsKey = useStore(toolNamesKey)
  const tools = [...new Set([...(toolsKey ? toolsKey.split('\n') : []), ...(initial.checks.must_call ?? []), ...(initial.checks.must_not_call ?? [])])]
  const [name, setName] = useState(initial.name)
  const [task, setTask] = useState(initial.task)
  const [contains, setContains] = useState((initial.checks.contains_any ?? []).join('\n'))
  const [exact, setExact] = useState(initial.checks.exact ?? '')
  const [use, setUse] = useState<Record<string, 'must' | 'never' | undefined>>(
    Object.fromEntries([...(initial.checks.must_call ?? []).map((t) => [t, 'must']), ...(initial.checks.must_not_call ?? []).map((t) => [t, 'never'])]),
  )
  const [maxTurns, setMaxTurns] = useState(initial.checks.max_turns ? String(initial.checks.max_turns) : '')
  const [busy, setBusy] = useState(false)
  const saveTest = useStore((s) => s.saveTest)

  const checks: TestChecks = {
    contains_any: contains
      .split('\n')
      .map((w) => w.trim())
      .filter(Boolean),
    exact: exact.trim(),
    must_call: tools.filter((t) => use[t] === 'must'),
    must_not_call: tools.filter((t) => use[t] === 'never'),
    max_turns: /^\d+$/.test(maxTurns.trim()) && +maxTurns > 0 ? +maxTurns : null,
  }
  const words = checksWords(checks)
  const save = async () => {
    setBusy(true)
    const ok = await saveTest({ ...(initial.id ? { id: initial.id } : {}), name: name.trim() || task.trim().slice(0, 60), task, checks })
    setBusy(false)
    if (ok) {
      if (!initial.id) useStore.getState().notify('Saved as a test. It’s on the Test tab.', 'success')
      onClose()
    }
  }

  return (
    <Modal title={initial.id ? 'Change the test' : 'Save as a test'} onClose={onClose}>
      <div className="tt-form">
        <p className="insp-text small muted">A test is a task and what a right run looks like. On the Test tab it runs 10 times, so you see whether it's right every time or only sometimes.</p>
        <Field label="Name">
          <input className="plain" value={name} onChange={(e) => setName(e.target.value)} placeholder="Two copies of Dune" />
        </Field>
        <Field label="Task" help="What the agent is asked. It replaces the Task brick's words for this test only. For a Conversation: the person's messages, one per line.">
          <textarea className="plain" rows={3} value={task} onChange={(e) => setTask(e.target.value)} />
        </Field>
        <div className="section-title">Right if…</div>
        <Field label="The answer contains any of these" help={answer ? `One per line. This run's answer: “${answer.length > 160 ? answer.slice(0, 159) + '…' : answer}”` : 'One per line, like 22.49. Capitals don’t matter.'}>
          <textarea className="plain" rows={2} value={contains} onChange={(e) => setContains(e.target.value)} placeholder="22.49" />
        </Field>
        <Field label="The answer is exactly" help="Capitals, spaces and a final full stop don't matter. Fill in both this and the words above, and both must be true.">
          <input className="plain" value={exact} onChange={(e) => setExact(e.target.value)} placeholder="(leave empty)" />
        </Field>
        {tools.length > 0 && (
          <div className="field">
            <span className="field-label">Tools</span>
            <div className="tt-toolrows">
              {tools.map((t) => (
                <div key={t} className="tt-toolrow">
                  <span className="mono">{t}</span>
                  <div className="segmented">
                    {(
                      [
                        [undefined, 'Either way'],
                        ['must', 'Must use'],
                        ['never', 'Must not use'],
                      ] as const
                    ).map(([v, label]) => (
                      <button key={label} className={use[t] === v ? 'active' : ''} onClick={() => setUse({ ...use, [t]: v })}>
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
        <Field label="At most this many turns" help="Leave empty for no limit beyond the Stop brick's.">
          <input className="plain tt-num" value={maxTurns} onChange={(e) => setMaxTurns(e.target.value.replace(/\D/g, ''))} placeholder="—" inputMode="numeric" />
        </Field>
        <div className={`tt-words ${words ? '' : 'none'}`}>{words || 'Add at least one check, or the test can’t say right or wrong.'}</div>
        <div className="tt-form-actions">
          <button className="btn small" onClick={onClose}>
            Cancel
          </button>
          <button className="btn primary small" onClick={save} disabled={busy || !task.trim() || !words}>
            {initial.id ? 'Save changes' : 'Save test'}
          </button>
        </div>
      </div>
    </Modal>
  )
}

/** What stops the tests from running, in plain words (null when nothing does). */
function useBlocked(paidOk: boolean, count: number): string | null {
  const analysisOk = useStore((s) => !s.analysis || s.analysis.ok)
  const firstIssue = useStore((s) => s.analysis?.issues[0] ?? '')
  const allModels = useStore(modelsKey)
  const models = useStore((s) => s.models)
  if (!allModels.split('\n').some((l) => l.startsWith('Model\t'))) return 'Add a Model brick on the Build tab first.'
  if (!analysisOk) return `Fix the red bricks on the Build tab first. ${firstIssue}`
  return modelProblem(allModels, models, paidOk, count)
}

export default function TestTab() {
  const project = useStore((s) => s.project)
  const suite = useStore((s) => s.suite)
  const design = useStore((s) => s.analysis?.design ?? '')
  const modelName = useStore((s) => String(s.nodes.find((n) => n.data.kind === 'Model')?.data.params.model ?? ''))
  const buildTask = useStore((s) => startText(s.nodes))
  const [paidOk, setPaidOk] = useState(false)
  const [editing, setEditing] = useState<(Omit<Test, 'id'> & { id?: string }) | null>(null)
  const testCount = useStore((s) => s.project?.tests?.length ?? 0)
  const blocked = useBlocked(paidOk, testCount * 10)
  const paid = useStore((s) => anyPaid(modelsKey(s)))
  const nodes = useStore((s) => s.nodes)
  const kinds = useStore((s) => s.kinds)
  const { runTests, stopSuite, deleteTest, saveTest } = useStore.getState()
  if (!project) return null

  const tests = project.tests ?? []
  const running = suite?.status === 'running'
  // a stopped run kept nothing: show what was saved before it
  const resultOf = (t: Test): TestResult | undefined => (suite?.stopped ? undefined : suite?.tests.find((r) => r.test === t.id)) ?? project.results?.[t.id]

  const results = tests.map((t) => ({ t, r: resultOf(t) }))
  const withRuns = results.filter((x) => x.r && x.r.judged > 0 && x.r.runs.every((y) => y.status === 'done'))
  const always = withRuns.filter((x) => x.r!.passed === x.r!.judged).length
  const flaky = withRuns.filter((x) => x.r!.flaky).length
  const never = withRuns.filter((x) => x.r!.passed === 0).length
  const stale = results.some((x) => x.r && design && x.r.design !== design)
  const tries = suite ? suite.tests.flatMap((t) => t.runs) : []
  const doneTries = tries.filter((r) => r.status === 'done').length

  // every failure of the latest results, by group
  // tries of one test that went wrong the same way, for the same reason, are one entry
  const failures: { group: FailGroup; label: string; count: number; items: { t: Test; r: TestResult; why: string; xs: TestTry[] }[] }[] = []
  for (const { t, r } of results) {
    if (!r) continue
    for (const x of r.runs) {
      if (!x.group) continue
      let g = failures.find((f) => f.group === x.group)
      if (!g) failures.push((g = { group: x.group, label: r.groups.find((y) => y.group === x.group)?.label ?? x.group, count: 0, items: [] }))
      g.count += 1
      const same = g.items.find((it) => it.t.id === t.id && it.why === x.why && (it.xs[0].brick ?? null) === (x.brick ?? null))
      if (same) same.xs.push(x)
      else g.items.push({ t, r, why: x.why, xs: [x] })
    }
  }
  const ORDER: FailGroup[] = ['broke', 'looped', 'limit', 'wrong_tool', 'bad_input', 'no_tool', 'wrong_answer']
  failures.sort((a, b) => ORDER.indexOf(a.group) - ORDER.indexOf(b.group))

  return (
    <div className="testtab">
      <div className="tt-main">
        <header className="tt-head">
          <div>
            <h2>Tests</h2>
            <p className="insp-text muted">
              Each test is a task and what a right run looks like. Running them tries each one 10 times on your design as it is now, so you see which pass every time, which never do, and which only pass sometimes.
            </p>
          </div>
          <div className="tt-actions">
            {modelName && (
              <span className="tt-model">
                on <span className="mono">{modelName}</span>
              </span>
            )}
            {running ? (
              <button className="btn danger small" onClick={stopSuite}>
                ■ Stop
              </button>
            ) : (
              <button className="btn primary small" onClick={() => runTests(false)} disabled={!tests.length || !!blocked}>
                ▶ Run all, 10 tries each
              </button>
            )}
            {!running && withRuns.length > 0 && (
              <button className="btn small" onClick={() => runTests(true)} disabled={!!blocked} title="Different tries: the model answers afresh instead of the same tries coming back from the recording">
                New tries
              </button>
            )}
          </div>
        </header>
        {paid && (
          <label className="tt-paid">
            <input type="checkbox" checked={paidOk} onChange={(e) => setPaidOk(e.target.checked)} /> I know this costs money
          </label>
        )}
        {blocked && !running && tests.length > 0 && <div className="callout warn">{blocked}</div>}
        {running && (
          <div className="tt-progress">
            <Spinner /> {doneTries} of {tries.length} tries done. Unchanged tries come back from the recording at once; new ones take a few seconds each, a few at a time.
          </div>
        )}
        {!running && suite?.stopped && (
          <div className="callout info">
            You stopped that test run, so nothing from it was kept.{' '}
            {tests.some((t) => project.results?.[t.id]) ? 'The dots are from the run before.' : 'There was no earlier run to show.'}
          </div>
        )}
        {!running && stale && (
          <div className="callout info">You've changed the design since these results. Run again to test it as it is now. Until then the dots are for the earlier design.</div>
        )}
        {withRuns.length > 0 && !running && (
          <div className="tt-summary">
            {tests.length} test{tests.length === 1 ? '' : 's'}: {[always && `${always} pass${always === 1 ? 'es' : ''} every time`, flaky && `${flaky} ${flaky === 1 ? 'is' : 'are'} flaky (right only sometimes)`, never && `${never} never pass${never === 1 ? 'es' : ''}`].filter(Boolean).join(', ')}.
          </div>
        )}

        {tests.length === 0 ? (
          <div className="tt-empty">
            <h3>No tests yet</h3>
            <p className="insp-text muted">
              Run your agent on the Build tab, then press “Save as a test” on the run card. Or write one here.
            </p>
            <div className="tt-form-actions">
              {project.checks && (
                <button className="btn small" onClick={() => saveTest({ name: project.checks!.task, task: project.checks!.task, checks: project.checks!.expect })}>
                  Use the template's own task
                </button>
              )}
              <button className="btn primary small" onClick={() => setEditing({ name: '', task: buildTask, checks: {} })}>
                + New test
              </button>
            </div>
          </div>
        ) : (
          <div className="tt-list">
            {results.map(({ t, r }) => (
              <TestRow key={t.id} test={t} result={r} stale={!!r && !!design && r.design !== design} busy={running} onEdit={() => setEditing(t)} onDelete={() => deleteTest(t.id)} onRun={() => runTests(false, [t.id])} blocked={!!blocked} />
            ))}
            <button className="btn ghost small tt-add" onClick={() => setEditing({ name: '', task: buildTask, checks: {} })}>
              + New test
            </button>
          </div>
        )}
      </div>

      <aside className="tt-side">
        <div className="section-title">Where it goes wrong</div>
        {!withRuns.length && !running ? (
          <p className="insp-text small muted">Run the tests: every try that isn't right shows up here, sorted by what went wrong. Click one to open the run at the turn where it went wrong.</p>
        ) : failures.length === 0 ? (
          <p className="insp-text small muted">{running ? 'Nothing has gone wrong so far.' : 'Nothing went wrong: every try of every test was right.'}</p>
        ) : (
          failures.map((g) => (
            <div key={g.group} className="tt-group">
              <div className="tt-group-head">
                <b>{g.label}</b>
                <span className="tt-count">{g.count}</span>
              </div>
              <div className="tt-group-help">{GROUP_HELP[g.group]}</div>
              {g.items.map(({ t, r, why, xs }) => {
                const turns = [...new Set(xs.map((x) => x.turn))]
                return (
                  <div key={`${t.id}-${xs[0].run_id}`} className="tt-fail">
                    <button className="tt-fail-open" onClick={() => useStore.getState().openTry(t, r, xs[0].run_id)} title="Open the run at the turn where it went wrong">
                      <span className="tt-fail-head">
                        {t.name} · {xs.length === 1 ? `try ${xs[0].draw}` : `${xs.length} tries`}
                        {turns.length === 1 && turns[0] ? ` · turn ${turns[0]}` : ''}
                      </span>
                      <span className="tt-fail-why">{why}</span>
                    </button>
                    {xs[0].brick && brickName(nodes, kinds, xs[0].brick) && (
                      <button className="tt-fail-where" onClick={() => useStore.getState().showBrick(xs[0].brick!)} title="Show the brick it went wrong on, on the Build tab">
                        On {brickName(nodes, kinds, xs[0].brick)} · show on the canvas
                      </button>
                    )}
                    {xs.length > 1 && (
                      <span className="tt-fail-dots">
                        {xs.map((x) => (
                          <button key={x.run_id} className={`tdot small ${tryClass(x)}`} title={`Open try ${x.draw}`} aria-label={`Open try ${x.draw}`} onClick={() => useStore.getState().openTry(t, r, x.run_id)} />
                        ))}
                      </span>
                    )}
                  </div>
                )
              })}
            </div>
          ))
        )}
      </aside>

      {editing && <TestEditor initial={editing} onClose={() => setEditing(null)} />}
    </div>
  )
}

function TestRow({ test, result, stale, busy, blocked, onEdit, onDelete, onRun }: { test: Test; result?: TestResult; stale: boolean; busy: boolean; blocked: boolean; onEdit: () => void; onDelete: () => void; onRun: () => void }) {
  const [hover, setHover] = useState<TestTry | null>(null)
  const open = useStore((s) => s.openTry)
  const judged = result?.judged ?? 0
  const finished = !!result && result.runs.every((x) => x.status === 'done')
  // say "every time" or "never" only once all its tries are in; flaky can show as soon as it's both
  const verdict = !result || !judged ? null : result.flaky ? 'flaky' : !finished ? null : result.passed === judged ? 'always' : result.passed === 0 ? 'never' : null
  const firstBad = result?.runs.find((x) => x.passed === false || x.group)
  return (
    <div className={`tt-test ${verdict ?? ''} ${stale ? 'stale' : ''}`}>
      <div className="tt-top">
        <b className="tt-name">{test.name}</b>
        {verdict === 'flaky' && <span className="tt-badge flaky">flaky</span>}
        {verdict === 'always' && <span className="tt-badge always">passes every time</span>}
        {verdict === 'never' && <span className="tt-badge never">never passes</span>}
        <span className="tt-spacer" />
        {result && judged > 0 && (
          <span className="tt-rate">
            {result.passed} of {judged} right
          </span>
        )}
        <button className="btn ghost small" onClick={onRun} disabled={busy || blocked} title="Run only this test, 10 tries">
          ▶
        </button>
        <button className="btn ghost small" onClick={onEdit} disabled={busy}>
          Change
        </button>
        <button className="btn ghost small" onClick={onDelete} disabled={busy} aria-label="Delete this test" title="Delete this test">
          ✕
        </button>
      </div>
      {test.task !== test.name && <div className="tt-task">“{test.task}”</div>}
      <div className="tt-checks">{checksWords(test.checks)}</div>
      {result ? (
        <>
          <div className="tt-dots" onMouseLeave={() => setHover(null)}>
            {result.runs.map((x) => (
              <button
                key={x.run_id}
                className={`tdot ${tryClass(x)}`}
                onMouseEnter={() => setHover(x)}
                onFocus={() => setHover(x)}
                onClick={() => x.status === 'done' && open(test, result, x.run_id)}
                aria-disabled={x.status !== 'done'}
                aria-label={`Try ${x.draw}: ${x.why || x.status}`}
              />
            ))}
            {result.groups.length > 0 && (
              <span className="tt-groups">
                {result.groups.map((g) => (
                  <span key={g.group} className="tt-chip">
                    {g.label} ×{g.count}
                  </span>
                ))}
              </span>
            )}
          </div>
          <div className="tt-why">
            {hover ? (
              <>
                <b>Try {hover.draw}:</b> {hover.status !== 'done' ? (hover.status === 'queued' ? 'waiting its turn.' : 'running…') : hover.why}
                {hover.status === 'done' && <span className="muted"> Click to open it{hover.turn ? ` at turn ${hover.turn}` : ''}.</span>}
              </>
            ) : firstBad && firstBad.status === 'done' ? (
              <span className="muted">
                For example, try {firstBad.draw}: {firstBad.why} Point at a dot for its reason, click it to open the run.
              </span>
            ) : (
              <span className="muted">Point at a dot for what happened, click it to open the run.</span>
            )}
          </div>
        </>
      ) : (
        <div className="tt-why muted">Not run yet.</div>
      )}
    </div>
  )
}
