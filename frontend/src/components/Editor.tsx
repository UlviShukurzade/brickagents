import { useCallback, useEffect, useMemo, useRef, type DragEvent } from 'react'
import { Background, BackgroundVariant, Controls, MiniMap, Panel, ReactFlow, useReactFlow, type Edge, type IsValidConnection } from '@xyflow/react'
import BrickNode from './BrickNode'
import Inspector from './Inspector'
import RunCard from './RunCard'
import RunsPanel from './RunsPanel'
import { ReturnEdge, WireEdge, type Wire } from './Wires'
import { maxDur, portsOf, selectFrame, useStore, type BrickNode as BrickNodeT } from '../store'

const nodeTypes = { brick: BrickNode }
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
          <b>Click</b> to add a brick where it belongs, wired to the Model. Or drag it onto the canvas and wire it yourself.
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

/** Advance the recording's clock while it plays. */
function usePlayback() {
  useEffect(() => {
    let last = performance.now()
    let raf = 0
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      const s = useStore.getState()
      if (s.player.playing && s.tab === 'build') {
        const end = maxDur(selectFrame(s), s.player.mode) + 2.5
        const clock = Math.min(end, s.player.clock + dt * s.player.speed)
        s.setPlayer({ clock, playing: clock < end })
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])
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
      fitView({ padding: { top: '24px', bottom: '24px', left: '180px', right: '24px' }, maxZoom: 1, duration: 300 })
  }, [nodes, fitView, flowToScreenPosition])

  useEffect(() => {
    const t = setTimeout(() => fitView({ padding: { top: '24px', bottom: '24px', left: '180px', right: '24px' }, maxZoom: 1 }), 60)
    return () => clearTimeout(t)
  }, [project?.id, fitView])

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

  // the wires as drawn: labels, the result arcs going back to the model, and what the recording is doing now
  const wires = useMemo(() => {
    const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
    const played = nodes.find((n) => n.data.kind === 'Model')?.id
    const flows = new Set<string>()
    const thick: Record<string, number> = {}
    if (frame) {
      const { now, clock, run } = frame
      const a = now.active
      if (!now.done) {
        if (a.kind === 'model') {
          flows.add('mem')
          if (clock - a.start < 1) {
            if (a.turn === 1) flows.add('task')
            else {
              const prev = run.segs[run.segs.indexOf(a) - 1]
              if (prev?.kind === 'tool') flows.add(`ret:${prev.call.name}`)
            }
          }
        }
        if (a.kind === 'tool') flows.add(`call:${a.call.name}`)
      } else if (clock - run.dur < 2.5) flows.add('stop')
      if (frame.ten)
        frame.runs.forEach((_, i) =>
          new Set(frame.ten!.states[i].past.filter((s) => s.kind === 'tool').map((s) => (s.kind === 'tool' ? s.call.name : ''))).forEach(
            (n) => (thick[n] = (thick[n] ?? 0) + 1),
          ),
        )
    }
    const out: Wire[] = []
    let labelledCall = false
    for (const e of edges) {
      const s = byId[e.source]
      const t = byId[e.target]
      const name = String(t?.data.params.name ?? '')
      const fromPlayed = e.source === played
      let key = ''
      let label: string | undefined
      const cls: string[] = []
      if (e.sourceHandle === 'tools') {
        cls.push('tools')
        key = fromPlayed ? `call:${name}` : ''
        if (!labelledCall) label = 'asks for a tool'
      } else if (e.targetHandle === 'memory') {
        cls.push('mem')
        key = e.target === played ? 'mem' : ''
      } else if (s?.data.kind === 'Task' && e.target === played) key = 'task'
      else if (fromPlayed && e.sourceHandle === 'answer') {
        key = 'stop'
        label = 'answer'
      }
      if (analysis?.edges_bad.includes(e.id) || analysis?.nodes[e.target]?.error?.includes('wire')) cls.push('edge-bad')
      if (key && flows.has(key)) cls.push('flow')
      const style = e.sourceHandle === 'tools' && frame?.ten ? { strokeWidth: 2 + (thick[name] ?? 0) * 0.9 } : undefined
      out.push({ ...e, type: 'wire', className: cls.join(' '), data: { label }, style })
      if (e.sourceHandle === 'tools' && t?.data.kind === 'Tool') {
        out.push({
          id: `ret-${e.id}`,
          source: e.target,
          sourceHandle: 'ret',
          target: e.source,
          targetHandle: 'ret',
          type: 'return',
          className: `ret ${fromPlayed && flows.has(`ret:${name}`) ? 'flow' : ''}`,
          selectable: false,
          deletable: false,
          focusable: false,
          data: { label: labelledCall ? undefined : 'result goes back' },
        })
        labelledCall = true
      }
    }
    return out
  }, [nodes, edges, analysis, frame])

  return (
    <div className="canvas" ref={wrapRef} onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      <ReactFlow<BrickNodeT, Wire>
        nodes={nodes}
        edges={wires}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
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
        <Controls showInteractive={false} position="bottom-left" />
        <MiniMap
          style={{ width: 150, height: 110 }}
          pannable
          zoomable
          position="bottom-right"
          nodeColor={(n) => useStore.getState().kinds[(n as BrickNodeT).data.kind]?.color ?? '#666'}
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
