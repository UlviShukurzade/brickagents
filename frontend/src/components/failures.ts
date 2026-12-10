import { useMemo } from 'react'
import type { FailGroup, Project, SuiteState, Test, TestResult, TestTry } from '../api'
import { useStore } from '../store'

/** Each test's latest results: the test run going on now (unless it was stopped), else the saved ones. */
export function latestResults(project: Project | null, suite: SuiteState | null): { t: Test; r: TestResult | undefined }[] {
  return (project?.tests ?? []).map((t) => ({ t, r: (suite?.stopped ? undefined : suite?.tests.find((r) => r.test === t.id)) ?? project?.results?.[t.id] }))
}

/** One try that went wrong, and on which test. stale: its test ran on an earlier design. */
export type Failure = { t: Test; r: TestResult; x: TestTry; label: string; stale: boolean }
export type Failures = {
  by: Record<string, Failure[]> // by the brick it went wrong on
  tries: number // every finished try of every test
  unplaced: number // tries that went wrong in results saved before tries said where
  stale: 'none' | 'some' | 'all' // how many tests' results are for an earlier design
}

/** Every try of the latest test results that went wrong, by the brick it went wrong on. */
export function failuresByBrick(project: Project | null, suite: SuiteState | null, design: string): Failures {
  const by: Record<string, Failure[]> = {}
  let tries = 0
  let unplaced = 0
  let old = 0
  let tests = 0
  for (const { t, r } of latestResults(project, suite)) {
    if (!r) continue
    tests++
    const stale = !!design && r.design !== design
    if (stale) old++
    for (const x of r.runs) {
      if (x.status !== 'done') continue
      tries++
      if (!x.group) continue
      const label = r.groups.find((g) => g.group === x.group)?.label ?? x.group
      if (x.brick) (by[x.brick] ??= []).push({ t, r, x, label, stale })
      else unplaced++
    }
  }
  return { by, tries, unplaced, stale: old === 0 ? 'none' : old === tests ? 'all' : 'some' }
}

export function useFailures(): Failures {
  const project = useStore((s) => s.project)
  const suite = useStore((s) => s.suite)
  const design = useStore((s) => s.analysis?.design ?? '')
  return useMemo(() => failuresByBrick(project, suite, design), [project, suite, design])
}

/** The ways it went wrong on one brick, most often first: [{label, group, n}]. */
export function kindsOf(fs: Failure[]): { label: string; group: FailGroup; n: number }[] {
  const out: { label: string; group: FailGroup; n: number }[] = []
  for (const f of fs) {
    const k = out.find((o) => o.group === f.x.group)
    if (k) k.n++
    else out.push({ label: f.label, group: f.x.group!, n: 1 })
  }
  return out.sort((a, b) => b.n - a.n)
}

/** "1 try" / "3 tries" */
export const triesWord = (n: number) => `${n} ${n === 1 ? 'try' : 'tries'}`

/** Said of a brick's failures: '' (all for this design), or which of them are from before the latest edits. */
export function staleWords(fs: Failure[]): string {
  const old = fs.filter((f) => f.stale).length
  if (!old) return ''
  return old === fs.length ? 'From test runs before your latest edits.' : `${triesWord(old)} of these ${old === 1 ? 'is' : 'are'} from before your latest edits.`
}

/** "3 of 30 tries" */
export const ofTries = (n: number, total: number) => `${n} of ${total} ${total === 1 ? 'try' : 'tries'}`
