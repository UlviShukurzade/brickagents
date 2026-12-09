import { BaseEdge, getBezierPath, type Edge, type EdgeProps } from '@xyflow/react'

export type WireData = { label?: string }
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
    </>
  )
}

