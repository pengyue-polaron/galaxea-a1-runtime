import { useEffect, useState, type FormEvent } from "react"
import { ArrowRight, Circle, Plus, Save, Square } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select"
import { Switch } from "@/components/ui/switch"
import { FormMessage, Status, type Confirm, type Tone } from "@/components/feedback"
import { errorMessage, json, useCommand } from "@/lib/api"
import type { useCatalog } from "@/lib/catalog"
import { inputGate, type CollectionStatus } from "@/lib/contracts"

const phases: Record<string, { label: string; tone?: Tone }> = {
  ready: { label: "Ready", tone: "ok" },
  preparing: { label: "Preparing to record" },
  recording: { label: "Recording", tone: "error" },
  saving: { label: "Saving" },
  review: { label: "Recording stopped" },
  discarding: { label: "Discarding" },
  resetting: { label: "Resetting" },
  stopping: { label: "Ending session" },
  stopped: { label: "Ended" },
  succeeded: { label: "Completed", tone: "ok" },
  completed: { label: "Completed", tone: "ok" },
  failed: { label: "Collection failed", tone: "error" },
}

const confirmations: Record<string, Parameters<Confirm>[0]> = {
  reset: { title: "Return to start position", description: "Both arms will return to the collection start position.", action: "Reset" },
  discard: { title: "Discard this recording", description: "Discard this recording and reset the arm to the start position.", action: "Discard episode" },
  stop: { title: "End session", description: "End this collection and stop its driver.", action: "End session" },
}
const DRIVER_HANDOFF_TIMEOUT_MS = 50000
const TASKS_PATH = "/api/collection/tasks"

type Task = { id: string; name: string; collection: string; prompt: string }
type TaskLibrary = { tasks: Task[] }
type Registration = TaskLibrary & { task_id: string }

function recordingClock(seconds: number) {
  const elapsed = Math.floor(seconds)
  const fields = [Math.floor(elapsed / 3600), Math.floor(elapsed / 60) % 60, elapsed % 60]
  return (fields[0] ? fields : fields.slice(1)).map((field) => String(field).padStart(2, "0")).join(":")
}

export function Collection({ status, enabled, registry, confirm, openOperations }: {
  status?: CollectionStatus
  enabled: boolean
  registry: ReturnType<typeof useCatalog>
  confirm: Confirm
  openOperations: () => void
}) {
  const command = useCommand()
  const workflow = status?.available ? status : null
  const session = workflow?.workflow === "collect" ? workflow : null
  const driver = workflow?.active && workflow.workflow === "driver" ? workflow : null
  const revision = workflow ? `${workflow.run_id}:${workflow.revision}` : null
  const [submitted, setSubmitted] = useState<string | null>(null)
  const [accepted, setAccepted] = useState("")
  const [selectedId, setSelectedId] = useState("")
  const [resetSetting, setResetSetting] = useState<{ runId: string; value: boolean }>()
  const actions = new Set(session?.input_actions.map(({ id }) => id))
  const runId = session?.run_id
  const reportedReset = actions.has("disable_reset_after_save") ? true : actions.has("enable_reset_after_save") ? false : null
  useEffect(() => {
    if (runId && reportedReset !== null) setResetSetting({ runId, value: reportedReset })
  }, [runId, reportedReset])
  const resetAfterSave = reportedReset ?? (resetSetting?.runId === runId && resetSetting?.value === true)
  const toggleAction = resetAfterSave ? "disable_reset_after_save" : "enable_reset_after_save"
  const allowed = enabled && !!session?.active && !!runId && session.state !== "stopping"
    && !command.pending && accepted !== inputGate(session)
  const progress = session?.progress ?? []
  const destination = progress.find(({ id }) => id === "destination")?.detail
  const episode = progress.find(({ id }) => id === "collection")
  const elapsed = progress.find(({ id }) => id === "capture")?.current
  const activity = episode?.phase || progress.at(-1)?.phase
  const phase = session?.input_phase || (activity === "ready" ? "" : activity) || ""
  const display = session ? phases[session.state] || phases[phase] || { label: "Starting" } : null
  const saving = session?.input_phase === "recording"
  const primary = saving ? actions.has("stop_recording") ? "stop_recording" : "save" : "start"
  const resetPending = session?.active && actions.has(toggleAction)
  const secondary = session?.active ? [
    { id: "save_without_reset", label: "Save and hold pose" },
    { id: "discard", label: "Discard episode", danger: true },
  ].filter(({ id }) => actions.has(id)) : []
  const starting = revision !== null && submitted === revision
  const occupied = workflow?.active && !session && !driver
  const title = session?.active ? "Collection session" : "Collect episodes"

  function send(action: string) {
    if (!allowed || !session || (action !== "stop" && !actions.has(action))) return
    void command.run(async () => {
      const prompt = action === "stop" && saving
        ? { ...confirmations.stop, description: "Save this recording before ending the session if you want to keep it. Ending the session stops its driver." }
        : confirmations[action]
      if (prompt && !(await confirm(prompt))) return
      await json("/api/action", { values: { action, run_id: session.run_id, revision: session.input_revision } })
      setAccepted(inputGate(session))
    })
  }

  return (
    <section className="collection-section" aria-label="Data collection">
      <header className="collection-heading">
        <h2>{title}</h2>
        {display && <Status role="status" tone={display.tone}>{display.label}</Status>}
      </header>
      <div className="collection-body">
        {session?.active ? (
          <>
            {episode?.current != null && <p className="episode-count">Episode <strong>{episode.current}</strong>
              {saving && elapsed != null && <span className="recording-clock" aria-label="Elapsed recording time">{recordingClock(elapsed)}</span>}
            </p>}
            <dl className="collection-destination">
              <div><dt>Collection</dt><dd>{session.name.replace(/^collect:/, "")}</dd></div>
              {destination && <div><dt>Prompt</dt><dd>{destination}</dd></div>}
            </dl>
            {phase === "preparing" && <p className="muted">Hold still until recording starts.</p>}
            <div className="workflow-actions">
              {actions.has(primary) && (
                <Button className="collection-primary" disabled={!allowed} onClick={() => send(primary)}>
                  {primary === "stop_recording" ? <Square /> : saving ? <Save /> : <Circle />}
                  {primary === "stop_recording" ? "Stop recording" : saving ? "Save episode" : "Record next episode"}
                </Button>
              )}
              {actions.has("reset_after_stop") && <Button disabled={!allowed} onClick={() => send("reset_after_stop")}>Reset both arms</Button>}
              {actions.has("keep_pose_after_stop") && <Button variant="secondary" disabled={!allowed} onClick={() => send("keep_pose_after_stop")}>Keep current pose</Button>}
              {actions.has("reset") && <Button variant="secondary" disabled={!allowed} onClick={() => send("reset")}>Reset position</Button>}
            </div>
            {resetPending && <Label className="check-field">
              <Switch checked={resetAfterSave} disabled={!allowed || session.input_phase !== "ready"}
                onCheckedChange={() => send(toggleAction)} />
              Reset after saving
            </Label>}
            <div className="collection-footer">
              <Button variant="ghost" className="danger" size="sm" disabled={!allowed} onClick={() => send("stop")}>End session</Button>
              {secondary.length > 0 && (
                <details className="collection-more">
                  <summary>More actions</summary>
                  <div className="collection-extra">
                    {secondary.map(({ id, label, danger }) => (
                      <Button key={id} variant="secondary" size="sm" className={danger ? "danger" : ""}
                        disabled={!allowed} onClick={() => send(id)}>{label}</Button>
                    ))}
                  </div>
                </details>
              )}
            </div>
          </>
        ) : occupied ? (
          <div className="workflow-actions">
            <p className="muted">Another operation is running.</p>
            <Button variant="ghost" size="sm" onClick={openOperations}>View operations <ArrowRight /></Button>
          </div>
        ) : starting ? <p className="muted" role="status">Starting collection…</p> : (
          <div className="collection-start">
            <CollectionSetup disabled={!enabled || !workflow || driver?.state === "stopping"}
              driverRunId={driver?.run_id} registry={registry} confirm={confirm}
              selectedId={selectedId} onSelect={setSelectedId}
              onStarted={() => { setSubmitted(revision); command.setMessage(undefined) }} />
            {workflow && !enabled && <p className="muted">Read-only mode.</p>}
            {!workflow && <p className="muted">The operation service is unavailable.</p>}
            {session?.state === "failed" && <Button variant="ghost" size="sm" onClick={openOperations}>View error <ArrowRight /></Button>}
          </div>
        )}
        {progress.length > 0 && session?.active && (
          <details className="progress-details">
            <summary>Collection progress</summary>
            <dl className="progress-list">{progress.filter(({ id }) => id !== "destination").map(({ id, label, current, total, detail, phase }) => (
              <div key={id}><dt>{label}</dt><dd>{[
                current === null ? "" : total === null ? current : `${current} / ${total}`,
                detail || phase,
              ].filter((value) => value !== "").join(" · ")}</dd></div>
            ))}</dl>
          </details>
        )}
        <FormMessage message={command.message} />
      </div>
    </section>
  )
}

function CollectionSetup({ disabled, driverRunId, registry, selectedId, onSelect, confirm, onStarted }: {
  disabled: boolean
  driverRunId?: string
  registry: ReturnType<typeof useCatalog>
  selectedId: string
  onSelect: (id: string) => void
  confirm: Confirm
  onStarted: () => void
}) {
  const command = useCommand()
  const [library, setLibrary] = useState<TaskLibrary | null>(null)
  const [loadError, setLoadError] = useState("")
  const [reload, setReload] = useState(0)
  const [adding, setAdding] = useState(false)
  const [name, setName] = useState("")
  const config = registry.catalog?.workflows.find(({ id }) => id === "collect")?.fields
    .find(({ name }) => name === "config")?.default
  const task = library?.tasks.find(({ id }) => id === selectedId)
  const enteringName = adding || library?.tasks.length === 0
  const busy = disabled || command.pending

  useEffect(() => {
    const controller = new AbortController()
    setLoadError("")
    void json<TaskLibrary>(TASKS_PATH, { signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setLibrary(result) })
      .catch((error) => { if (!controller.signal.aborted) setLoadError(errorMessage(error)) })
    return () => controller.abort()
  }, [reload])

  function register(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !name.trim()) return
    void command.run(async () => {
      const result = await json<Registration>(TASKS_PATH, { values: { task_name: name.trim() } })
      setLibrary(result)
      onSelect(result.task_id)
      setName("")
      setAdding(false)
    })
  }

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !task || typeof config !== "string") return
    void command.run(async () => {
      if (!(await confirm({
        title: "Start collection",
        description: "Both arms will reset, then recording starts. Clear the work area and hold still until Recording appears.",
        action: "Reset and record",
      }))) return
      await json("/api/collect", {
        values: {
          config,
          task_id: task.id,
          ...(driverRunId && { driver_run_id: driverRunId }),
        },
        timeoutMs: DRIVER_HANDOFF_TIMEOUT_MS,
      })
      onStarted()
    })
  }

  if (loadError) return <div className="collection-start">
    <FormMessage message={{ text: loadError, error: true }} />
    <Button variant="secondary" size="sm" onClick={() => setReload((value) => value + 1)}>Retry</Button>
  </div>
  if (!library) return <p className="muted" role="status">Loading tasks…</p>

  return <div className="collection-start">
    {enteringName ? (
      <form className="task-form" onSubmit={register}>
        <div className="task-field">
          <Label htmlFor="new-task-name">Task Name</Label>
          <Input id="new-task-name" value={name} onChange={(event) => setName(event.currentTarget.value)}
            placeholder="e.g. Place the block in the tray" required disabled={busy} autoFocus={adding} />
        </div>
        <div className="workflow-actions">
          <Button type="submit" disabled={busy || !name.trim()}>Register task</Button>
          {library.tasks.length > 0 && <Button type="button" variant="ghost" disabled={command.pending}
            onClick={() => { setAdding(false); command.setMessage(undefined) }}>Cancel</Button>}
        </div>
      </form>
    ) : (
      <form className="task-form" onSubmit={start}>
        <div className="task-field">
          <Label htmlFor="collection-task-name">Task Name</Label>
          <div className="task-select-row">
            <NativeSelect id="collection-task-name" className="w-full" value={task?.id ?? ""} disabled={command.pending}
              onChange={(event) => { onSelect(event.currentTarget.value); command.setMessage(undefined) }}>
              <NativeSelectOption value="" disabled>Select a task</NativeSelectOption>
              {library.tasks.map((item) => (
                <NativeSelectOption key={item.id} value={item.id}>
                  {item.name}{library.tasks.some((other) => other.id !== item.id && other.name === item.name) && ` · ${item.collection}`}
                </NativeSelectOption>
              ))}
            </NativeSelect>
            <Button type="button" variant="ghost" disabled={busy}
              onClick={() => { setAdding(true); command.setMessage(undefined) }}><Plus />New task</Button>
          </div>
        </div>
        {task && <dl className="collection-destination">
          <div><dt>Collection</dt><dd>{task.collection}</dd></div>
          <div><dt>Prompt</dt><dd>{task.prompt}</dd></div>
        </dl>}
        <Button type="submit" className="collection-primary" disabled={busy || !task || typeof config !== "string"}>
          <Circle />{command.pending ? "Starting…" : "Start collection"}
        </Button>
      </form>
    )}
    <FormMessage message={command.message} />
  </div>
}
