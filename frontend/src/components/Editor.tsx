import { useCallback, useEffect, useMemo, useRef, type DragEvent } from 'react'
import { Background, BackgroundVariant, Controls, MiniMap, Panel, ReactFlow, useReactFlow, type Edge, type IsValidConnection, type Node, type NodeProps } from '@xyflow/react'
import BrickNode from './BrickNode'
import Inspector from './Inspector'
import FirstMove from './FirstMove'
import RunCard from './RunCard'
import RunsPanel from './RunsPanel'
import { ReturnEdge, WireEdge, type Moving, type Wire } from './Wires'
import { argsText, askerOf } from '../player'
import { maxDur, portsOf, segBrick, selectFrame, useStore, type BrickNode as BrickNodeT, type Frame } from '../store'

/** The dashed box around a specialist and its own tools: its own conversation, apart from the model that asks it. */
type FrameNode = Node<{ name: string; active: boolean }, 'frame'>
function SpecialistFrame({ data }: NodeProps<FrameNode>) {
  return (
    <div className={`sp-frame ${data.active ? 'active' : ''}`}>
      <span className="sp-frame-label">
        <b className="mono">{data.name}</b>’s own conversation · it only sees what it’s asked
      </span>
    </div>
  )
}

const nodeTypes = { brick: BrickNode, frame: SpecialistFrame }
// leave room on the left for the run card floating over the canvas, when there is room to leave
const fitPadding = (width: number) => ({ top: '24px', bottom: '24px', left: width > 900 ? '300px' : '24px', right: '24px' }) as const
const edgeTypes = { wire: WireEdge, return: ReturnEdge }

function Palette() {
  const catalog = useStore((s) => s.catalog)
  const addBrick = useStore((s) => s.addBrick)
  const tidy = useStore((s) => s.tidy)
  const onDragStart = (e: DragEvent, type: string) => {
    e.dataTransfer.setData('application/brick', type)
    e.dataTransfer.effectAllowed = 'move'
  }
  return (
    <aside className="palette">
      <div className="palette-head">
        <div className="palette-hint">
          <b>Click</b> to add a brick where it belongs, wired to the Model. Select a Specialist first to give it a tool of its own. Or drag it onto the canvas and wire it yourself.
        </div>
      </div>
      <div className="palette-list">
        {catalog?.kinds.map((k) => (
          <button
            key={k.type}
            className="palette-item"
            draggable
            onDragStart={(e) => onDragStart(e, k.type)}
            onClick={() => addBrick(k.type)}
            title={k.description}
            style={{ ['--c' as string]: k.color }}
          >
            <span className="dot" />
            <span>
              {k.label}
              <span className="pk-desc">{k.description.split('. ')[0].replace(/\.$/, '')}.</span>
            </span>
          </button>
        ))}
      </div>
      <div className="palette-foot">
        <button className="btn small" onClick={tidy} title="Lay the bricks out around each Model">
          Tidy up
        </button>
      </div>
    </aside>
  )
}

/** Advance the clock while a recording plays, or follow a live run in real time; poll a live run for new steps. */
function usePlayback() {
  useEffect(() => {
    let last = performance.now()
    let raf = 0
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      const s = useStore.getState()
      if (s.player.playing && s.tab === 'build') {
        const f = selectFrame(s)
        if (s.source === 'live' && f && !f.run.finished) {
          // follow the run you're watching as it happens, but never ahead of what has happened
          const clock = Math.min(f.run.dur, s.player.clock + dt)
          if (clock !== s.player.clock) s.setPlayer({ clock })
        } else {
          const end = maxDur(f, s.player.mode) + 2.5
          const speed = s.source === 'live' ? Math.max(4, s.player.speed) : s.player.speed
          const clock = Math.min(end, s.player.clock + dt * speed)
          s.setPlayer({ clock, playing: clock < end })
        }
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    const poll = setInterval(() => useStore.getState().pollLive(), 250)
    const models = setInterval(() => useStore.getState().refreshModels(), 15000)
    useStore.getState().refreshModels()
    return () => {
      cancelAnimationFrame(raf)
      clearInterval(poll)
      clearInterval(models)
    }
  }, [])
}

/**
 * The text travelling along the wires right now: a tool request going out and its result coming back,
 * the message a brick hands on, a specialist being asked, a Check sending an answer back.
 * Keyed by wire id (a result goes back along `ret-<wire>`).
 */
function movingText(frame: Frame | null, edges: Edge[]): Record<string, Moving> {
  const out: Record<string, Moving> = {}
  if (!frame || frame.now.done) return out
  const a = frame.now.active
  if (!a || a.kind === 'done' || a.kind === 'queued') return out
  const { run, clock } = frame
  const b = segBrick(frame, a)
  const f = Math.min(1, Math.max(0, (clock - a.start) / Math.max(0.01, a.end - a.start)))
  const i = run.segs.indexOf(a)
  // the agent's latest answer before now (recordings made before Routers and Checks noted their message)
  const lastAnswer = () => {
    for (let j = i - 1; j >= 0; j--) {
      const s = run.segs[j]
      if (s.kind === 'model' && !s.purpose && !s.parent) return s.fin.text
    }
    return run.task
  }
  const askedFrom = (callId: string | null | undefined) => {
    const m = askerOf(run, callId, a)
    return m ? segBrick(frame, m) : null
  }
  if (a.kind === 'tool' && b) {
    // the wire from the model that made this very call (a tool or specialist can be wired to several)
    const wire = edges.find((e) => e.source === askedFrom(a.call.id) && e.target === b && e.sourceHandle === 'tools')
    if (!wire) return out
    if (wire.targetHandle === 'asked') out[`ret-${wire.id}`] = { text: a.call.result, f, tone: 'result' } // a specialist's answer, going back
    else if (f < 0.5) out[wire.id] = { text: `${a.call.name}(${argsText(a.call.arguments)})`, f: f * 2, tone: 'call' }
    else out[`ret-${wire.id}`] = { text: a.call.result, f: (f - 0.5) * 2, tone: 'result' }
    return out
  }
  if (a.kind === 'model' && b) {
    // the message arriving, over the first part of the turn (a live turn grows as it goes: use the time itself)
    const g = a.pending ? (clock - a.start) / 0.8 : f / 0.4
    if (g >= 1) return out
    if (a.sent.asked != null) {
      // a specialist's first turn: the request, from the model that asked it
      const wire = edges.find((e) => e.source === askedFrom(a.parent) && e.target === b && e.targetHandle === 'asked')
      if (wire) out[wire.id] = { text: a.sent.asked, f: g, tone: 'message' }
      return out
    }
    const prev = run.segs[i - 1]
    // a Router, a Check, a person's message or a tool result already carried it along its wire
    if (prev && ['tool', 'said', 'route', 'check'].includes(prev.kind)) return out
    if (prev && segBrick(frame, prev) === b) return out
    const said = [...a.sent.parts].reverse().find((p) => p.kind === 'task' || p.kind === 'user')
    if (!said) return out
    if (prev && prev.kind === 'human') {
      const wire = edges.find((e) => e.source === segBrick(frame, prev) && e.target === b && e.sourceHandle === (prev.approved ? 'approve' : 'reject'))
      if (wire) out[wire.id] = { text: said.text, f: g, tone: 'message' }
      return out
    }
    const from = prev ? segBrick(frame, prev) : frame.fallback.start
    const wire = edges.find((e) => e.source === from && e.target === b && e.targetHandle === 'in')
    if (wire) out[wire.id] = { text: said.text, f: g, tone: 'message' }
    return out
  }
  if (a.kind === 'said') {
    const wire = edges.find((e) => e.source === frame.fallback.start && e.sourceHandle === 'next')
    if (wire) out[wire.id] = { text: a.message, f, tone: 'message' }
  } else if (a.kind === 'route' && b) {
    // the message the Router got, going the way it picked
    const wire = edges.find((e) => e.source === b && e.sourceHandle === (a.route === 'otherwise' ? 'otherwise' : `route:${a.route}`))
    if (wire) out[wire.id] = { text: a.message ?? lastAnswer(), f, tone: 'message' }
  } else if (a.kind === 'check' && b) {
    const wire = edges.find((e) => e.source === b && e.sourceHandle === (a.check.passed ? 'pass' : 'retry'))
    if (wire && a.check.passed) out[wire.id] = { text: a.check.message ?? lastAnswer(), f, tone: 'message' }
    else if (wire && a.check.feedback) out[wire.id] = { text: a.check.feedback, f, tone: 'feedback' }
  }
  return out
}

/** Across ten runs: how many runs went along each wire that's a choice (a tool, a way out, pass or try again). */
function choiceCounts(frame: Frame | null, edges: Edge[]): Record<string, number> {
  const took: Record<string, number> = {}
  if (!frame?.ten) return took
  frame.runs.forEach((run, i) => {
    const used = new Set<string>()
    for (const s of frame.ten!.states[i].past) {
      const b = segBrick(frame, s)
      if (!b) continue
      if (s.kind === 'tool') {
        // only the wire from the model that made the call
        const m = askerOf(run, s.call.id, s)
        const from = m ? segBrick(frame, m) : null
        edges.filter((e) => e.source === from && e.target === b && e.sourceHandle === 'tools').forEach((e) => used.add(e.id))
      }
      if (s.kind === 'route') edges.filter((e) => e.source === b && e.sourceHandle === (s.route === 'otherwise' ? 'otherwise' : `route:${s.route}`)).forEach((e) => used.add(e.id))
      if (s.kind === 'check') edges.filter((e) => e.source === b && e.sourceHandle === (s.check.passed ? 'pass' : s.check.feedback ? 'retry' : '-')).forEach((e) => used.add(e.id))
    }
    used.forEach((id) => (took[id] = (took[id] ?? 0) + 1))
  })
  return took
}

/** The wires the run is moving along right now. */
function flowingWires(frame: Frame | null, edges: Edge[]): Set<string> {
  const on = new Set<string>()
  if (!frame) return on
  const { now, clock, run } = frame
  const a = now.active
  const b = a ? segBrick(frame, a) : null
  const into = (t: string | null, handle: string) => edges.filter((e) => e.target === t && e.targetHandle === handle).forEach((e) => on.add(e.id))
  const between = (s: string | null, t: string | null) => edges.filter((e) => e.source === s && e.target === t).forEach((e) => on.add(e.id))
  const i = run.segs.indexOf(a)
  const prevModel = [...run.segs.slice(0, Math.max(0, i))].reverse().find((s) => s.kind === 'model')
  if (!now.done && a) {
    if (a.kind === 'model' && b) {
      into(b, 'memory')
      into(b, 'knowledge')
      if (clock - a.start < 1) {
        const prev = run.segs[i - 1]
        if (!prev) into(b, 'in')
        else if (prev.kind === 'tool') {
          const call = edges.find((e) => e.source === b && e.target === segBrick(frame, prev) && e.sourceHandle === 'tools')
          if (call) on.add(`ret-${call.id}`)
        } else between(segBrick(frame, prev), b)
      }
    }
    if (a.kind === 'tool' && b && edges.some((e) => e.target === b && e.targetHandle === 'asked')) {
      // a specialist's answer, going back to the model that asked it
      edges.filter((e) => e.target === b && e.targetHandle === 'asked').forEach((e) => on.add(`ret-${e.id}`))
    } else if (a.kind === 'tool' && b && prevModel) between(segBrick(frame, prevModel), b)
    if (a.kind === 'route') between(b, a.target)
    if ((a.kind === 'waiting' || a.kind === 'human') && b) into(b, 'in')
  } else if (now.done && clock - run.dur < 2.5) {
    const lastModel = [...run.segs].reverse().find((s) => s.kind === 'model')
    const m = lastModel ? segBrick(frame, lastModel) : null
    edges.filter((e) => e.source === m && e.sourceHandle === 'answer').forEach((e) => on.add(e.id))
    into(segBrick(frame, run.segs[run.segs.length - 1]), 'in')
  }
  return on
}

function Canvas() {
  const nodes = useStore((s) => s.nodes)
  const edges = useStore((s) => s.edges)
  const analysis = useStore((s) => s.analysis)
  const kinds = useStore((s) => s.kinds)
  const project = useStore((s) => s.project)
  const frame = useStore(selectFrame)
  const { onNodesChange, onEdgesChange, onConnect, addBrick, checkpoint, undo, redo, selectTurn } = useStore.getState()
  const { screenToFlowPosition, fitView, flowToScreenPosition } = useReactFlow()
  const wrapRef = useRef<HTMLDivElement>(null)
  usePlayback()

  // a brick added off screen (clicked in the palette): bring everything back into view
  const count = useRef(nodes.length)
  useEffect(() => {
    const grew = nodes.length > count.current
    count.current = nodes.length
    const box = wrapRef.current?.getBoundingClientRect()
    const added = nodes[nodes.length - 1]
    if (!grew || !box || !added) return
    const w = added.measured?.width ?? 240
    const h = added.measured?.height ?? 120
    const a = flowToScreenPosition(added.position)
    const b = flowToScreenPosition({ x: added.position.x + w, y: added.position.y + h })
    if (a.x < box.left + 180 || a.y < box.top || b.x > box.right || b.y > box.bottom)
      fitView({ padding: fitPadding(wrapRef.current?.clientWidth ?? 1200), maxZoom: 1, duration: 300 })
  }, [nodes, fitView, flowToScreenPosition])

  useEffect(() => {
    const t = setTimeout(() => fitView({ padding: fitPadding(wrapRef.current?.clientWidth ?? 1200), maxZoom: 1 }), 60)
    return () => clearTimeout(t)
  }, [project?.id, fitView])

  // a brick asked for from elsewhere (the Test tab, the overview): bring it into view
  const focus = useStore((s) => s.focus)
  useEffect(() => {
    if (!focus) return
    const t = setTimeout(() => {
      fitView({ nodes: [{ id: focus.id }], padding: 1.2, maxZoom: 1, duration: 300 })
      useStore.setState({ focus: null }) // once: coming back to the Build tab later doesn't jump to it again
    }, 120)
    return () => clearTimeout(t)
  }, [focus, fitView])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea, select, [contenteditable]')) return
      const mod = e.metaKey || e.ctrlKey
      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (mod && e.key.toLowerCase() === 'y') {
        e.preventDefault()
        redo()
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [undo, redo])

  const onDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault()
      const type = e.dataTransfer.getData('application/brick')
      if (!type) return
      const p = screenToFlowPosition({ x: e.clientX, y: e.clientY })
      addBrick(type, { x: p.x - 100, y: p.y - 30 })
    },
    [screenToFlowPosition, addBrick],
  )

  const isValidConnection: IsValidConnection<Edge> = useCallback(
    (c) => {
      if (c.source === c.target) return false
      const s = nodes.find((n) => n.id === c.source)
      const t = nodes.find((n) => n.id === c.target)
      if (!s || !t) return false
      const sp = portsOf(kinds[s.data.kind], s.data.params).find((p) => p.id === c.sourceHandle && p.dir === 'out')
      const tp = portsOf(kinds[t.data.kind], t.data.params).find((p) => p.id === c.targetHandle && p.dir === 'in')
      if (!sp || !tp || sp.kind !== tp.kind) return false
      if (!sp.many && edges.some((e) => e.source === c.source && e.sourceHandle === c.sourceHandle)) return false
      if (!tp.many && edges.some((e) => e.target === c.target && e.targetHandle === c.targetHandle)) return false
      return !edges.some((e) => e.source === c.source && e.target === c.target && e.sourceHandle === c.sourceHandle)
    },
    [nodes, edges, kinds],
  )

  // a frame behind each specialist and its own tools; it lights up while the specialist works
  const shown = useMemo(() => {
    const active = frame && !frame.now.done ? frame.now.active : null
    const frames: FrameNode[] = []
    // everything a specialist can reach through its tools port is its own: its tools, and its own specialists' too
    const below = (id: string, seen: string[] = []): string[] => {
      for (const e of edges)
        if (e.source === id && e.sourceHandle === 'tools' && !seen.includes(e.target)) {
          seen.push(e.target)
          below(e.target, seen)
        }
      return seen
    }
    // how many specialists deep it goes, so a frame around another frame sits a little further out
    const depth = (id: string, path: string[] = []): number =>
      1 + Math.max(0, ...edges.filter((e) => e.source === id && e.sourceHandle === 'tools' && !path.includes(e.target) && nodes.find((n) => n.id === e.target)?.data.kind === 'Specialist').map((e) => depth(e.target, [...path, id])))
    for (const sp of nodes.filter((n) => n.data.kind === 'Specialist')) {
      const own = below(sp.id).filter((id) => id !== sp.id)
      const boxes = [sp.id, ...own].flatMap((id) => {
        const n = nodes.find((x) => x.id === id)
        return n ? [{ x: n.position.x, y: n.position.y, w: n.measured?.width ?? 240, h: n.measured?.height ?? 120 }] : []
      })
      const extra = (depth(sp.id) - 1) * 22
      const x0 = Math.min(...boxes.map((b) => b.x)) - 22 - extra
      const y0 = Math.min(...boxes.map((b) => b.y)) - 52 - extra * 2
      const x1 = Math.max(...boxes.map((b) => b.x + b.w)) + 22 + extra
      const y1 = Math.max(...boxes.map((b) => b.y + b.h)) + 22 + extra
      const on = !!active?.parent && !!active.brick && [sp.id, ...own].includes(active.brick)
      frames.push({
        id: `frame-${sp.id}`,
        type: 'frame',
        position: { x: x0, y: y0 },
        width: x1 - x0,
        height: y1 - y0,
        data: { name: String(sp.data.params.name || 'specialist'), active: on },
        selectable: false,
        draggable: false,
        connectable: false,
        focusable: false,
        zIndex: -1,
      })
    }
    return [...frames, ...nodes] as (FrameNode | BrickNodeT)[]
  }, [nodes, edges, frame])

  // the wires as drawn: labels, the result arcs going back to the model, and what the run is doing now
  const wires = useMemo(() => {
    const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
    const flows = flowingWires(frame, edges)
    const moving = movingText(frame, edges)
    const took = choiceCounts(frame, edges)
    const choice = (e: Edge) => e.sourceHandle === 'tools' || e.sourceHandle === 'otherwise' || e.sourceHandle?.startsWith('route:') || e.sourceHandle === 'pass' || e.sourceHandle === 'retry'
    const out: Wire[] = []
    let labelledCall = false
    for (const e of edges) {
      const s = byId[e.source]
      const t = byId[e.target]
      let label: string | undefined
      const cls: string[] = []
      if (e.sourceHandle === 'tools') {
        cls.push('tools')
        if (t?.data.kind === 'Specialist') label = 'asks it'
        else if (!labelledCall) label = 'asks for a tool'
      } else if (e.targetHandle === 'memory') cls.push('mem')
      else if (e.targetHandle === 'knowledge') cls.push('know')
      else if (s?.data.kind === 'Model' && e.sourceHandle === 'answer') label = 'answer'
      else if (e.sourceHandle?.startsWith('route:') || e.sourceHandle === 'otherwise') label = e.sourceHandle.replace('route:', '')
      else if (e.sourceHandle === 'approve' || e.sourceHandle === 'reject') label = e.sourceHandle
      if (analysis?.edges_bad.includes(e.id)) cls.push('edge-bad')
      if (flows.has(e.id)) cls.push('flow')
      const counted = frame?.ten && choice(e)
      // how many of the runs went this way (a way out keeps its name: "billing · 6 of 10")
      if (counted) label = `${label && e.sourceHandle !== 'tools' ? `${label} · ` : ''}${took[e.id] ?? 0} of ${frame!.runs.length}`
      const style = counted ? { strokeWidth: 1.5 + (took[e.id] ?? 0) * 0.9 } : undefined
      out.push({ ...e, type: 'wire', className: cls.join(' '), data: { label, moving: moving[e.id] }, style })
      if (e.sourceHandle === 'tools' && (t?.data.kind === 'Tool' || t?.data.kind === 'Specialist')) {
        out.push({
          id: `ret-${e.id}`,
          source: e.target,
          sourceHandle: t.data.kind === 'Specialist' ? 'retout' : 'ret',
          target: e.source,
          targetHandle: 'ret',
          type: 'return',
          className: `ret ${flows.has(`ret-${e.id}`) ? 'flow' : ''}`,
          selectable: false,
          deletable: false,
          focusable: false,
          data: { label: t.data.kind === 'Specialist' ? 'its answer goes back' : labelledCall ? undefined : 'result goes back', moving: moving[`ret-${e.id}`] },
        })
        labelledCall = true
      }
    }
    return out
  }, [nodes, edges, analysis, frame])

  return (
    <div className="canvas" ref={wrapRef} onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      <ReactFlow<BrickNodeT | FrameNode, Wire>
        nodes={shown}
        edges={wires}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange as never}
        onEdgesChange={onEdgesChange as never}
        onConnect={onConnect}
        onNodeDragStart={() => checkpoint()}
        onNodeClick={() => selectTurn(null)}
        onPaneClick={() => selectTurn(null)}
        isValidConnection={isValidConnection as never}
        deleteKeyCode={['Backspace', 'Delete']}
        minZoom={0.2}
        maxZoom={2}
        snapToGrid
        snapGrid={[8, 8]}
        defaultEdgeOptions={{ type: 'wire' }}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={24} size={1.2} />
        <Panel position="top-left">
          <RunCard />
        </Panel>
        <Panel position="top-right">
          <FirstMove />
        </Panel>
        <Controls showInteractive={false} position="bottom-left" />
        <MiniMap
          style={{ width: 150, height: 110 }}
          pannable
          zoomable
          position="bottom-right"
          nodeColor={(n) => (n.type === 'frame' ? 'transparent' : (useStore.getState().kinds[(n as BrickNodeT).data.kind]?.color ?? '#666'))}
          maskColor="rgba(10,12,16,0.7)"
        />
      </ReactFlow>
    </div>
  )
}

export default function Editor() {
  return (
    <div className="editor">
      <Palette />
      <Canvas />
      <RunsPanel />
      <Inspector />
    </div>
  )
}
