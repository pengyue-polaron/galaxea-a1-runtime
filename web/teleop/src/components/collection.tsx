import { useEffect, useState, type FormEvent } from "react"
import { ArrowRight, Circle, Plus, Save } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { FormMessage, Status, type Confirm, type Tone } from "@/components/feedback"
import { errorMessage, json, useCommand } from "@/lib/api"
import type { useCatalog } from "@/lib/catalog"
import { inputGate, type CollectionStatus, type WorkflowField } from "@/lib/contracts"

const phases: Record<string, { label: string; tone?: Tone }> = {
  ready: { label: "Ready", tone: "ok" },
  preparing: { label: "Preparing to record" },
  recording: { label: "Recording", tone: "error" },
  saving: { label: "Saving" },
  discarding: { label: "Discarding" },
  resetting: { label: "Resetting" },
  stopping: { label: "Ending session" },
  stopped: { label: "Ended" },
  succeeded: { label: "Completed", tone: "ok" },
  completed: { label: "Completed", tone: "ok" },
  failed: { label: "Collection failed", tone: "error" },
}

const confirmations: Record<string, Parameters<Confirm>[0]> = {
  reset: { title: "Return to start position", description: "The arm will move to the collection start position.", action: "Reset" },
  discard: { title: "Discard this recording", description: "Discard this recording and reset the arm to the start position.", action: "Discard episode" },
  stop: { title: "End session", description: "End this collection and stop its driver.", action: "End session" },
}
const DRIVER_HANDOFF_TIMEOUT_MS = 50000
const TASK_SETS_PATH = "/api/collection/tasks"
const ONE_TIME_PROMPT = "_one_time"

type TaskSet = { id: string; label: string; prompts: { id: string; text: string }[] }
type TaskLibrary = { task_sets: TaskSet[] }
type Registration = TaskLibrary & { task_set: string; prompt_id: string }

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
  const episode = progress.find(({ id }) => id === "collection")
  const elapsed = progress.find(({ id }) => id === "capture")?.current
  const activity = episode?.phase || progress.at(-1)?.phase
  const phase = session?.input_phase || (activity === "ready" ? "" : activity) || ""
  const display = session ? phases[session.state] || phases[phase] || { label: "Starting" } : null
  const saving = session?.input_phase === "recording"
  const primary = saving ? "save" : "start"
  const resetPending = session?.active && actions.has(toggleAction)
  const secondary = session?.active ? [
    { id: "save_without_reset", label: "Save and hold pose" },
    { id: "discard", label: "Discard episode", danger: true },
  ].filter(({ id }) => actions.has(id)) : []
  const starting = revision !== null && submitted === revision
  const occupied = workflow?.active && !session && !driver
  const title = session?.active ? session.name.replace(/^collect:/, "") || "Collecting" : "Collect episodes"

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
            {phase === "ready" && <p className="muted">Use the leader to teleoperate.</p>}
            {phase === "preparing" && <p className="muted">Hold still until recording starts.</p>}
            <div className="workflow-actions">
              {actions.has(primary) && (
                <Button className="collection-primary" disabled={!allowed} onClick={() => send(primary)}>
                  {saving ? <Save /> : <Circle />}{saving ? "Save episode" : "Start recording"}
                </Button>
              )}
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
            <p className="muted">Choose a task set and prompt.</p>
            <CollectionSetup disabled={!enabled || !workflow || driver?.state === "stopping"}
              driverRunId={driver?.run_id} registry={registry}
              onStarted={() => { setSubmitted(revision); command.setMessage(undefined) }} />
            {workflow && !enabled && <p className="muted">Read-only mode.</p>}
            {!workflow && <p className="muted">The operation service is unavailable.</p>}
            {session?.state === "failed" && <Button variant="ghost" size="sm" onClick={openOperations}>View error <ArrowRight /></Button>}
          </div>
        )}
        {progress.length > 0 && session?.active && (
          <details className="progress-details">
            <summary>Collection progress</summary>
            <dl className="progress-list">{progress.map(({ id, label, current, total, detail, phase }) => (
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

function CollectionSetup({ disabled, driverRunId, registry, onStarted }: {
  disabled: boolean
  driverRunId?: string
  registry: ReturnType<typeof useCatalog>
  onStarted: () => void
}) {
  const [open, setOpen] = useState(false)
  const [driverAtOpen, setDriverAtOpen] = useState<string>()
  const { catalog, error, retry } = registry
  const command = useCommand()
  const fields = catalog?.workflows.find(({ id }) => id === "collect")?.fields
  function changeOpen(next: boolean) {
    if (command.pending && !next) return
    command.setMessage(undefined)
    if (next) setDriverAtOpen(driverRunId)
    setOpen(next)
  }

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogTrigger asChild><Button className="collection-primary" disabled={disabled}><Plus />New collection</Button></DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>New collection</DialogTitle>
          <DialogDescription>Select an existing prompt or register a new one.</DialogDescription>
        </DialogHeader>
        {fields?.some(({ name, options }) => name === "config" && options?.length) ? (
          <CollectionForm fields={fields} disabled={disabled || command.pending} message={command.message} driverHandoff={!!driverAtOpen}
            onCancel={() => changeOpen(false)} onSubmit={(values) => void command.run(async () => {
              command.setMessage({ text: "Starting collection…" })
              await json("/api/collect", driverAtOpen ? {
                values: { ...values, driver_run_id: driverAtOpen },
                timeoutMs: DRIVER_HANDOFF_TIMEOUT_MS,
              } : { values })
              onStarted()
              setOpen(false)
            })} />
        ) : (
          <>
            {error || catalog ? (
              <FormMessage message={{ text: error || "No collection configuration is available.", error: true }} />
            ) : <p className="muted" role="status">Loading collection configuration…</p>}
            <DialogFooter>
              {error && <Button variant="secondary" onClick={retry}>Retry</Button>}
              <Button variant="ghost" onClick={() => changeOpen(false)}>Cancel</Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}

function CollectionForm({ fields, disabled, driverHandoff, message, onCancel, onSubmit }: {
  fields: WorkflowField[]
  disabled: boolean
  driverHandoff: boolean
  message?: { text: string; error?: boolean }
  onCancel: () => void
  onSubmit: (values: Record<string, FormDataEntryValue>) => void
}) {
  const config = fields.find(({ name }) => name === "config")
  const configs = config?.options ?? []
  const [configuration, setConfiguration] = useState(() => configs.find(({ value }) => value === config?.default)?.value ?? configs[0]?.value ?? "")
  const [library, setLibrary] = useState<TaskLibrary | null>(null)
  const [libraryError, setLibraryError] = useState("")
  const [attempt, setAttempt] = useState(0)
  const [setId, setSetId] = useState("")
  const [promptId, setPromptId] = useState("")
  const [oneTimePrompt, setOneTimePrompt] = useState("")
  const [experiment, setExperiment] = useState<string | null>(null)
  const [registering, setRegistering] = useState<"set" | "prompt">()
  const selected = library?.task_sets.find(({ id }) => id === setId)
  const task = promptId === ONE_TIME_PROMPT
    ? oneTimePrompt
    : selected?.prompts.find(({ id }) => id === promptId)?.text ?? ""
  const experimentField = fields.find(({ name }) => name === "experiment")

  useEffect(() => {
    const controller = new AbortController()
    setLibraryError("")
    json<TaskLibrary>(TASK_SETS_PATH, { signal: controller.signal })
      .then((value) => { if (!controller.signal.aborted) setLibrary(value) })
      .catch((error: unknown) => { if (!controller.signal.aborted) setLibraryError(errorMessage(error)) })
    return () => controller.abort()
  }, [attempt])

  if (registering) {
    return <RegisterPrompt mode={registering} setId={setId} onBack={() => setRegistering(undefined)}
      onRegistered={(result) => {
        setLibrary(result)
        setSetId(result.task_set)
        setPromptId(result.prompt_id)
        setRegistering(undefined)
      }} />
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!disabled && task) onSubmit(Object.fromEntries(new FormData(event.currentTarget)))
  }

  return (
    <form className="field-form" onSubmit={submit}>
      <div className="field">
        <div className="form-field-heading">
          <Label htmlFor="collection-task-set">Task set</Label>
          <Button type="button" variant="ghost" size="sm" disabled={disabled || !library}
            onClick={() => setRegistering("set")}><Plus />New task set</Button>
        </div>
        <NativeSelect id="collection-task-set" value={setId} disabled={disabled || !library?.task_sets.length}
          onChange={(event) => { setSetId(event.currentTarget.value); setPromptId("") }}>
          <NativeSelectOption value="">{library?.task_sets.length ? "Choose a task set" : library ? "No task sets yet" : "Loading task sets…"}</NativeSelectOption>
          {library?.task_sets.map(({ id, label }) => <NativeSelectOption key={id} value={id}>{label}</NativeSelectOption>)}
        </NativeSelect>
        {libraryError && <div className="workflow-actions">
          <FormMessage message={{ text: libraryError, error: true }} />
          <Button type="button" size="sm" variant="ghost" onClick={() => setAttempt((current) => current + 1)}>Retry</Button>
        </div>}
      </div>
      <div className="field">
        <div className="form-field-heading">
          <Label htmlFor="collection-prompt">Prompt</Label>
          {selected && <Button type="button" variant="ghost" size="sm" disabled={disabled}
            onClick={() => setRegistering("prompt")}><Plus />Register prompt</Button>}
        </div>
        <NativeSelect id="collection-prompt" value={promptId} required disabled={disabled}
          onChange={(event) => setPromptId(event.currentTarget.value)}>
          <NativeSelectOption value="">{selected ? "Choose a prompt" : "Choose a task set first"}</NativeSelectOption>
          {selected?.prompts.map(({ id, text }) => <NativeSelectOption key={id} value={id}>{text}</NativeSelectOption>)}
          <NativeSelectOption value={ONE_TIME_PROMPT}>Use a one-time prompt</NativeSelectOption>
        </NativeSelect>
        {promptId === ONE_TIME_PROMPT && (
          <Textarea aria-label="One-time prompt" rows={2} required value={oneTimePrompt}
            onChange={(event) => setOneTimePrompt(event.currentTarget.value)} />
        )}
        <input type="hidden" name="task" value={task} />
      </div>
      <label className="field">Experiment name
        <Input name="experiment" autoComplete="off" placeholder={experimentField?.placeholder} required
          value={experiment ?? selected?.id ?? ""} onChange={(event) => setExperiment(event.currentTarget.value)} />
      </label>
      {configs.length > 1 ? (
        <details className="progress-details">
          <summary>Collection configuration</summary>
          <NativeSelect name="config" aria-label="Collection configuration" required value={configuration} onChange={(event) => setConfiguration(event.currentTarget.value)}>
            {configs.map(({ value, label }) => <NativeSelectOption key={value} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </details>
      ) : <input type="hidden" name="config" value={configuration} />}
      <p className="muted">
        {driverHandoff && "Collection will take over from the standalone driver. "}
        The arm and leader will reset at startup. Clear the work area first.
      </p>
      <FormMessage message={message} />
      <DialogFooter>
        <Button type="button" variant="ghost" onClick={onCancel}>Cancel</Button>
        <Button type="submit" disabled={disabled || !task}>Start and reset</Button>
      </DialogFooter>
    </form>
  )
}

function RegisterPrompt({ mode, setId, onBack, onRegistered }: {
  mode: "set" | "prompt"
  setId: string
  onBack: () => void
  onRegistered: (result: Registration) => void
}) {
  const command = useCommand()
  const newSet = mode === "set"

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = new FormData(event.currentTarget)
    void command.run(async () => {
      onRegistered(await json<Registration>(TASK_SETS_PATH, { values: {
        task_set: newSet ? values.get("task_set") : setId,
        prompt: values.get("prompt"),
        new_set: newSet,
      } }))
    })
  }

  return (
    <form className="field-form" onSubmit={submit}>
      <h3 className="font-semibold">{newSet ? "New task set" : "Register prompt"}</h3>
      {newSet ? (
        <label className="field">Task set ID
          <Input name="task_set" autoComplete="off" placeholder="pick_blocks" maxLength={80} required />
        </label>
      ) : <p className="muted">Task set: {setId}</p>}
      <label className="field">{newSet ? "First prompt" : "Prompt text"}
        <Textarea name="prompt" rows={3} required placeholder="Place the red block in the tray" />
      </label>
      <FormMessage message={command.message} />
      <DialogFooter>
        <Button type="button" variant="ghost" disabled={command.pending} onClick={onBack}>Back</Button>
        <Button type="submit" disabled={command.pending}>{newSet ? "Create task set" : "Register prompt"}</Button>
      </DialogFooter>
    </form>
  )
}
