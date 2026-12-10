import { useEffect, useMemo, useRef, useState } from 'react'
import { ReactFlowProvider } from '@xyflow/react'
import { api, type ProjectSummary, type Template } from './api'
import { useStore } from './store'
import Editor from './components/Editor'
import TestTab from './components/TestTab'
import { Empty, Modal, Spinner } from './components/ui'

/** Check the design (in plain words) whenever it changes. */
function useAnalysis() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const sig = useMemo(
    () => JSON.stringify([nodes.map((n) => [n.id, n.data.kind, n.data.params]), edges.map((e) => [e.id, e.source, e.sourceHandle, e.target, e.targetHandle])]),
    [nodes, edges],
  )
  useEffect(() => {
    let cancelled = false
    const t = setTimeout(async () => {
      try {
        const res = await api.analyze(useStore.getState().graph())
        if (!cancelled) useStore.setState({ analysis: res })
      } catch {
        /* backend restarting; the next edit retries */
      }
    }, 180)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [sig])
}

/** Save the project shortly after any change. */
function useAutosave() {
  const project = useStore((s) => s.project)
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const sig = useMemo(
    () => (project ? JSON.stringify([project.id, project.name, useStore.getState().graph()]) : ''),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [project, nodes, edges],
  )
  const lastId = useRef<string | null>(null)
  const lastSig = useRef('')
  useEffect(() => {
    if (!project) return
    if (lastId.current !== project.id) {
      lastId.current = project.id
      lastSig.current = sig
      return
    }
    if (sig === lastSig.current) return
    lastSig.current = sig
    useStore.setState({ saving: 'saving' })
    const t = setTimeout(async () => {
      const s = useStore.getState()
      if (!s.project) return
      try {
        await api.saveProject({ id: s.project.id, name: s.project.name, graph: s.graph() })
        useStore.setState({ saving: 'saved' })
      } catch {
        useStore.setState({ saving: 'error' })
      }
    }, 700)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig])
}

/** A small picture of a template: its bricks where they sit, in their colors. */
function MiniGraph({ t }: { t: Template }) {
  const kinds = useStore((s) => s.kinds)
  const ns = t.graph.nodes
  const w = (k: string) => (k === 'Model' ? 290 : k === 'Tool' ? 232 : 214)
  const xs = ns.map((n) => n.position.x)
  const ys = ns.map((n) => n.position.y)
  const minX = Math.min(...xs) - 20
  const maxX = Math.max(...ns.map((n) => n.position.x + w(n.type))) + 20
  const minY = Math.min(...ys) - 20
  const maxY = Math.max(...ys) + 130
  const at = (id: string) => ns.find((n) => n.id === id)!
  return (
    <svg className="mini-graph" style={{ width: 96 }} viewBox={`${minX} ${minY} ${maxX - minX} ${maxY - minY}`} preserveAspectRatio="xMidYMid meet">
      {t.graph.edges.map((e, i) => {
        const a = at(e.source)
        const b = at(e.target)
        return (
          <line key={i} x1={a.position.x + w(a.type) / 2} y1={a.position.y + 50} x2={b.position.x + w(b.type) / 2} y2={b.position.y + 50} stroke="#3a4150" strokeWidth={14} />
        )
      })}
      {ns.map((n) => (
        <rect key={n.id} x={n.position.x} y={n.position.y} width={w(n.type)} height={n.type === 'Model' ? 150 : 100} rx={18} fill={kinds[n.type]?.color ?? '#666'} opacity={0.85} />
      ))}
    </svg>
  )
}

function TemplateGallery({ onClose, closable }: { onClose: () => void; closable: boolean }) {
  const [templates, setTemplates] = useState<Template[] | null>(null)
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const { openProject, notify } = useStore.getState()
  useEffect(() => {
    api.templates().then(setTemplates)
    api.projects().then(setProjects)
  }, [])
  const create = async (body: { template?: string; name?: string }, key: string) => {
    setBusy(key)
    try {
      const p = await api.createProject(body)
      await openProject(p.id)
      onClose()
    } catch (e) {
      notify((e as Error).message, 'error')
    } finally {
      setBusy(null)
    }
  }
  return (
    <Modal title="Start an agent" onClose={closable ? onClose : () => {}} wide>
      <p className="gallery-note">
        Each one comes with real recorded runs, so you can watch it work before you install a model. Then change it and see what changes.
      </p>
      <div className="tpl-grid">
        {templates?.map((t) => (
          <button key={t.id} className="tpl" onClick={() => create({ template: t.id }, t.id)} disabled={!!busy}>
            <MiniGraph t={t} />
            <div className="tpl-info">
              <div className="tpl-name">
                {t.name} {busy === t.id && <Spinner />}
              </div>
              <div className="tpl-sub">{t.subtitle}</div>
              <div className="tpl-desc">{t.description}</div>
            </div>
          </button>
        )) ?? <Spinner />}
        <button className="tpl" onClick={() => create({ name: 'Untitled agent' }, 'empty')} disabled={!!busy}>
          <div className="mini-graph" style={{ width: 96, display: 'grid', placeItems: 'center', color: 'var(--faint)', fontSize: 28 }}>+</div>
          <div className="tpl-info">
            <div className="tpl-name">Start empty {busy === 'empty' && <Spinner />}</div>
            <div className="tpl-sub">Build it brick by brick</div>
            <div className="tpl-desc">An empty canvas. Add a Task, a Model and a Stop, and the checks tell you what's missing.</div>
          </div>
        </button>
      </div>
      {projects.length > 0 && (
        <>
          <div className="section-title">Or open a recent one</div>
          <div className="recent">
            {projects.slice(0, 8).map((p) => (
              <button
                key={p.id}
                className="recent-item"
                onClick={async () => {
                  await openProject(p.id)
                  onClose()
                }}
              >
                <b>{p.name}</b>
                <span>{new Date(p.updated * 1000).toLocaleDateString()}</span>
              </button>
            ))}
          </div>
        </>
      )}
    </Modal>
  )
}

function TopBar({ onNew }: { onNew: () => void }) {
  const project = useStore((s) => s.project)
  const tab = useStore((s) => s.tab)
  const saving = useStore((s) => s.saving)
  const analysis = useStore((s) => s.analysis)
  const testing = useStore((s) => s.suite?.status === 'running')
  const { setTab, setProjectName } = useStore.getState()
  return (
    <header className="topbar">
      <div className="brand">
        <svg width="24" height="24" viewBox="0 0 64 64" aria-hidden>
          <rect x="4" y="34" width="27" height="22" rx="6" fill="#f4834a" />
          <rect x="33" y="34" width="27" height="22" rx="6" fill="#2fbfd0" />
          <rect x="18" y="8" width="28" height="22" rx="6" fill="#8b6cff" />
        </svg>
        <span>Brick Agents</span>
      </div>
      {project && <input className="project-name" value={project.name} onChange={(e) => setProjectName(e.target.value)} aria-label="Project name" />}
      <nav className="tabs">
        {(
          [
            ['build', 'Build'],
            ['test', 'Test'],
            ['deploy', 'Deploy'],
          ] as const
        ).map(([k, label], i) => (
          <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>
            <span className="step">{i + 1}</span>
            {label}
            {k === 'build' && analysis && !analysis.ok && <span className="tab-dot" />}
            {k === 'test' && testing && <span className="tab-dot running" />}
          </button>
        ))}
      </nav>
      <div className="topbar-right">
        <span className={`save-state ${saving}`}>{saving === 'saving' ? 'Saving…' : saving === 'error' ? 'Not saved' : saving === 'saved' ? 'Saved' : ''}</span>
        <button className="btn ghost small" onClick={onNew}>
          Agents
        </button>
      </div>
    </header>
  )
}

function Toast() {
  const toast = useStore((s) => s.toast)
  if (!toast) return null
  return (
    <div className={`toast ${toast.kind}`} onClick={() => useStore.setState({ toast: null })}>
      {toast.msg}
    </div>
  )
}

export default function App() {
  const project = useStore((s) => s.project)
  const tab = useStore((s) => s.tab)
  const catalog = useStore((s) => s.catalog)
  const [gallery, setGallery] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useAnalysis()
  useAutosave()
  useEffect(() => {
    // tests keep running (and their dots keep filling in) while you look at another tab
    const t = setInterval(() => useStore.getState().pollSuite(), 400)
    return () => clearInterval(t)
  }, [])

  useEffect(() => {
    ;(async () => {
      try {
        await useStore.getState().init()
        let last: string | null = null
        try {
          last = localStorage.getItem('brickagents:lastProject')
        } catch {
          /* storage unavailable */
        }
        if (last) {
          try {
            await useStore.getState().openProject(last)
            return
          } catch {
            /* project deleted */
          }
        }
        const projects = await api.projects()
        if (projects[0]) await useStore.getState().openProject(projects[0].id)
        else setGallery(true)
      } catch {
        setError('Can’t reach the Brick Agents backend. Start it with `./start.sh`, or `uv run brickagents` in the backend folder.')
      }
    })()
  }, [])

  if (error)
    return (
      <div className="boot">
        <div className="callout error">{error}</div>
      </div>
    )
  if (!catalog)
    return (
      <div className="boot">
        <Spinner />
      </div>
    )

  return (
    <div className="app">
      <TopBar onNew={() => setGallery(true)} />
      <div className="main">
        {project && (
          <>
            <div className="view" hidden={tab !== 'build'}>
              <ReactFlowProvider>
                <Editor />
              </ReactFlowProvider>
            </div>
            {tab === 'test' && (
              <div className="view">
                <TestTab />
              </div>
            )}
            {tab === 'deploy' && (
              <div className="view view-empty">
                <Empty title="Deploy comes later">
                  Here you'll download your agent as plain Python or LangGraph code with its tests, or serve it on this computer.
                </Empty>
              </div>
            )}
          </>
        )}
      </div>
      {(gallery || !project) && <TemplateGallery onClose={() => setGallery(false)} closable={!!project} />}
      <Toast />
    </div>
  )
}
