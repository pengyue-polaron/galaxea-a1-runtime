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
import { json, useCommand } from "@/lib/api"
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
  const activity = episode?.phase || progress.at(-1)?.phase
  const phase = session?.input_phase || (activity === "ready" ? "" : activity) || ""
  const display = session ? phases[session.state] || phases[phase] || { label: "Starting" } : null
  const saving = session?.input_phase === "recording"
  const primary = saving ? "save" : "start"
  const resetPending = session?.active && actions.has(toggleAction)
  const secondary = session?.active ? [
    { id: "save_without_reset", label: "Save and hold pose" },
    { id: "reset", label: "Return to start position" },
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
            {episode?.current != null && <p className="episode-count">Episode <strong>{episode.current}</strong></p>}
            {actions.has(primary) && (
              <Button className="collection-primary" disabled={!allowed} onClick={() => send(primary)}>
                {saving ? <Save /> : <Circle />}{saving ? "Save episode" : "Start recording"}
              </Button>
            )}
            <div className="collection-footer">
              <Button variant="ghost" className="danger" size="sm" disabled={!allowed} onClick={() => send("stop")}>End session</Button>
              {(resetPending || secondary.length > 0) && (
                <details className="collection-more">
                  <summary>More actions</summary>
                  <div className="collection-extra">
                    {secondary.map(({ id, label, danger }) => (
                      <Button key={id} variant="secondary" size="sm" className={danger ? "danger" : ""}
                        disabled={!allowed} onClick={() => send(id)}>{label}</Button>
                    ))}
                    {resetPending && <Label className="check-field">
                      <Switch checked={resetAfterSave} disabled={!allowed || session.input_phase !== "ready"}
                        onCheckedChange={() => send(toggleAction)} />
                      Reset after saving
                    </Label>}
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
            <p className="muted">Enter an experiment name and task prompt.</p>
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
          <DialogDescription>
            {driverAtOpen && "Collection will take over from the standalone driver. "}
            The arm and leader will reset at startup. Clear the work area first.
          </DialogDescription>
        </DialogHeader>
        {fields?.some(({ name, options }) => name === "config" && options?.length) ? (
          <CollectionForm fields={fields} disabled={disabled || command.pending} message={command.message}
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

function CollectionForm({ fields, disabled, message, onCancel, onSubmit }: {
  fields: WorkflowField[]
  disabled: boolean
  message?: { text: string; error?: boolean }
  onCancel: () => void
  onSubmit: (values: Record<string, FormDataEntryValue>) => void
}) {
  const config = fields.find(({ name }) => name === "config")
  const configs = config?.options ?? []
  const [configuration, setConfiguration] = useState(() => configs.find(({ value }) => value === config?.default)?.value ?? configs[0]?.value ?? "")
  const [task, setTask] = useState("")
  const experiment = fields.find(({ name }) => name === "experiment")
  const prompts = fields.find(({ name }) => name === "task")?.options ?? []

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!disabled) onSubmit(Object.fromEntries(new FormData(event.currentTarget)))
  }

  return (
    <form className="field-form" onSubmit={submit}>
      <label className="field">Experiment name<Input name="experiment" autoComplete="off"
        placeholder={experiment?.placeholder} required /></label>
      <label className="field">Task prompt
        <Textarea name="task" rows={3} required value={task} onChange={(event) => setTask(event.currentTarget.value)}
          placeholder="Example: Place the red block in the tray" />
      </label>
      {prompts.length > 0 && (
        <div className="field">
          <Label htmlFor="registered-prompt">Registered tasks</Label>
          <NativeSelect id="registered-prompt" defaultValue="" onChange={(event) => { if (event.currentTarget.value) setTask(event.currentTarget.value) }}>
            <NativeSelectOption value="">Choose a prompt</NativeSelectOption>
            {prompts.map(({ value, label }, index) => <NativeSelectOption key={index} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </div>
      )}
      {configs.length > 1 ? (
        <details className="progress-details">
          <summary>Collection configuration</summary>
          <NativeSelect name="config" aria-label="Collection configuration" required value={configuration} onChange={(event) => setConfiguration(event.currentTarget.value)}>
            {configs.map(({ value, label }) => <NativeSelectOption key={value} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </details>
      ) : <input type="hidden" name="config" value={configuration} />}
      <FormMessage message={message} />
      <DialogFooter>
        <Button type="button" variant="ghost" onClick={onCancel}>Cancel</Button>
        <Button type="submit" disabled={disabled}>Start and reset</Button>
      </DialogFooter>
    </form>
  )
}
