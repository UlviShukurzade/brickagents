import { BaseEdge, getBezierPath, type Edge, type EdgeProps } from '@xyflow/react'

/** Text travelling along the wire right now: f is how far along it is (0 to 1). */
export type Moving = { text: string; f: number; tone: 'call' | 'result' | 'message' | 'feedback' }
export type WireData = { label?: string; moving?: Moving }

/** A point on a wire's curve ("M x,y C x,y x,y x,y"), a fraction f of the way along. */
function pointOn(path: string, f: number): { x: number; y: number } | null {
  const n = (path.match(/-?\d+(\.\d+)?(e-?\d+)?/g) ?? []).map(Number)
  if (n.length < 8) return null
  const [x0, y0, x1, y1, x2, y2, x3, y3] = n
  const t = Math.min(1, Math.max(0, f))
  const u = 1 - t
  return {
    x: u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3,
    y: u * u * u * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3,
  }
}

/** The text itself, in a small bubble on the wire: what really passes from one brick to the next. */
function Bubble({ path, moving }: { path: string; moving: Moving }) {
  const p = pointOn(path, moving.f)
  if (!p) return null
  const text = moving.text.length > 40 ? moving.text.slice(0, 39) + '…' : moving.text || '(nothing)'
  const w = Math.min(250, 16 + text.length * 6.2)
  return (
    <g className={`bubble ${moving.tone}`} transform={`translate(${p.x - w / 2}, ${p.y - 11})`}>
      <rect width={w} height={21} rx={10.5} />
      <text x={w / 2} y={14.5} textAnchor="middle">
        {text}
      </text>
    </g>
  )
}
export type Wire = Edge<WireData, 'wire' | 'return'>

/** An ordinary wire, with an optional small label halfway along. */
export function WireEdge({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, style, interactionWidth }: EdgeProps<Wire>) {
  const [path, lx, ly] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition })
  return (
    <>
      <BaseEdge path={path} style={style} interactionWidth={interactionWidth} />
      {data?.label && (
        <text className="wire-label" x={lx} y={ly - 8} textAnchor="middle">
          {data.label}
        </text>
      )}
      {data?.moving && <Bubble path={path} moving={data.moving} />}
    </>
  )
}

/** A tool's result going back to the model that asked: drawn automatically, curving under the call. */
export function ReturnEdge({ sourceX, sourceY, targetX, targetY, data, style }: EdgeProps<Wire>) {
  const bend = 46
  const path = `M ${sourceX},${sourceY} C ${sourceX - 70},${sourceY + bend} ${targetX + 70},${targetY + bend} ${targetX},${targetY}`
  return (
    <>
      <BaseEdge path={path} style={style} interactionWidth={0} />
      {data?.label && (
        <text className="wire-label" x={(sourceX + targetX) / 2} y={(sourceY + targetY) / 2 + bend * 0.75 + 4} textAnchor="middle">
          {data.label}
        </text>
      )}
      {data?.moving && <Bubble path={path} moving={data.moving} />}
    </>
  )
}

