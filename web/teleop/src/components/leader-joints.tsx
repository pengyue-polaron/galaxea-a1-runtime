import { useEffect, useState } from "react"
import { FormMessage, Status } from "@/components/feedback"
import { Button } from "@/components/ui/button"
import { json, useCommand, usePoll } from "@/lib/api"
import type { Telemetry, WorkflowStatus } from "@/lib/contracts"

const workflowId = "leader-inspect"
const motors = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper"]
const minimumHighlight = 1
type Baseline = { runId: string; positions: Record<string, number> }

function angularDelta(value: number, baseline: number) {
  return value - baseline - 360 * Math.round((value - baseline) / 360)
}

export default function LeaderJoints({ telemetry }: { telemetry: Telemetry | null }) {
  const { value: status } = usePoll<WorkflowStatus>("/api/status", 750)
  const command = useCommand()
  const [baseline, setBaseline] = useState<Baseline | null>(null)
  const [resetPositions, setResetPositions] = useState<Record<string, number> | null>(null)
  const [resetMessage, setResetMessage] = useState("")
  const inspecting = status?.active && status.workflow === workflowId
  const runId = inspecting ? status.run_id : ""
  const positions = inspecting && telemetry?.workflow.available && telemetry.workflow.run_id === runId
    ? telemetry.leader_positions : null
  const ready = !!positions && motors.every((motor) => Number.isFinite(positions[`${motor}.pos`]))
  const blocked = !status?.control_enabled || command.pending || !!status.active && !inspecting

  useEffect(() => {
    const abort = new AbortController()
    void json<{ positions: Record<string, number> | null }>("/api/leader/reset", { signal: abort.signal })
      .then(({ positions }) => {
        if (abort.signal.aborted) return
        setResetPositions(positions)
        if (!positions) setResetMessage("Leader reset is disabled.")
      })
      .catch(() => { if (!abort.signal.aborted) setResetMessage("Reset positions unavailable.") })
    return () => abort.abort()
  }, [])

  useEffect(() => {
    if (!ready || !positions || !runId) return
    setBaseline((previous) => previous?.runId === runId ? previous : { runId, positions })
  }, [ready, positions, runId])

  const reference = baseline?.runId === runId ? baseline.positions : undefined
  const rows = motors.map((motor, id) => {
    const key = `${motor}.pos`
    const angle = ready ? positions[key] : undefined
    const reset = resetPositions?.[key]
    const origin = reference?.[key]
    const delta = angle === undefined || origin === undefined
      ? undefined
      : id === 6 ? angle - origin : angularDelta(angle, origin)
    const resetGap = angle === undefined || reset === undefined
      ? undefined
      : Math.abs(id === 6 ? angle - reset : angularDelta(angle, reset))
    return { id, motor, angle, reset, resetGap, delta, unit: id === 6 ? "%" : "°" }
  })
  const mostMoved = rows.slice(0, -1).reduce((largest, row) =>
    Math.abs(row.delta ?? 0) > Math.abs(largest.delta ?? 0) ? row : largest)
  const highlighted = Math.abs(mostMoved.delta ?? 0) >= minimumHighlight ? mostMoved.id : -1
  const failed = status?.state === "failed" && status.workflow === workflowId
  const issue = failed ? status.logs.filter((line) => line.startsWith("[FAIL]")).at(-1)?.replace(/^\[FAIL\]\s*/, "")
    ?? "Could not read the SO Leader. See Operations for the log." : undefined

  return (
    <section className="leader-joints">
      <header className="page-heading">
        <h1>Leader joints</h1>
        <Status role="status" tone={ready ? "ok" : failed ? "error" : "neutral"}>
          {ready ? "Reading · torque off" : inspecting ? "Waiting for readings" : failed ? "Read failed" : "Idle"}
        </Status>
      </header>
      <p>Support the arm and move one physical joint at a time. Set a fresh baseline before each check.</p>
      <div className="workflow-actions">
        {inspecting ? (
          <Button variant="secondary" disabled={blocked || status.state === "stopping"}
            onClick={() => void command.run(async () => {
              await json("/api/stop", { values: { run_id: runId } })
            })}>Stop readings</Button>
        ) : (
          <Button disabled={blocked} onClick={() => void command.run(async () => {
            await json("/api/start", { values: { workflow: workflowId, values: {} } })
          })}>Start readings</Button>
        )}
        <Button variant="ghost" disabled={!ready || !positions}
          onClick={() => { if (positions) setBaseline({ runId, positions }) }}>Set baseline</Button>
        {status?.active && !inspecting && <span className="muted">Another operation is running.</span>}
      </div>
      <FormMessage message={command.message ?? (issue ? { text: issue, error: true } : undefined)} />
      {resetMessage && <p className="muted" role="status">{resetMessage}</p>}
      <table className="leader-table">
        <caption className="sr-only">Live encoder positions, configured reset targets and change since the baseline</caption>
        <thead><tr><th scope="col">Motor ID</th><th scope="col">Encoder</th><th scope="col">Live position</th><th scope="col">Reset position</th><th scope="col">Since baseline</th></tr></thead>
        <tbody>{rows.map(({ id, motor, angle, reset, resetGap, delta, unit }) => (
          <tr key={id} data-moved={id === highlighted ? "" : undefined}>
            <th scope="row">{id}</th><td>{motor}</td>
            <td>{angle === undefined ? "—" : `${angle.toFixed(2)}${unit}`}</td>
            <td>
              {reset === undefined ? "—" : `${reset.toFixed(2)}${unit}`}
              {resetGap !== undefined && <small className="leader-reset-gap">{resetGap.toFixed(2)}{unit} away</small>}
            </td>
            <td>{delta === undefined ? "—" : `${delta > 0 ? "+" : ""}${delta.toFixed(2)}${unit}`}</td>
          </tr>
        ))}</tbody>
      </table>
    </section>
  )
}
