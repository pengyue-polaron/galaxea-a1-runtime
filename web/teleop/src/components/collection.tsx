import { useEffect, useState, type FormEvent } from "react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { FormMessage, Status, type Confirm, type Tone } from "@/components/feedback"
import { json, useCommand } from "@/lib/api"
import { fieldOptions, useCatalog } from "@/lib/catalog"
import { inputGate, type CollectionStatus, type WorkflowField } from "@/lib/contracts"

const phases: Record<string, string> = {
  ready: "Ready", preparing: "Preparing", recording: "Recording", saving: "Saving",
  discarding: "Discarding", resetting: "Resetting", stopping: "Stopping",
  stopped: "Stopped", succeeded: "Completed", completed: "Completed", failed: "Failed",
}
const tones: Record<string, Tone> = { Ready: "ok", Recording: "error", Failed: "error", Stopping: "warning" }
const confirmations: Record<string, { title: string; description: string }> = {
  reset: { title: "Reset position", description: "Move the powered robot to its tracked collection start pose?" },
  discard: { title: "Discard episode", description: "Discard the current episode without saving it?" },
  stop: { title: "End session", description: "Stop the active collection session?" },
}

export function Collection({ status, enabled, confirm }: {
  status?: CollectionStatus
  enabled: boolean
  confirm: Confirm
}) {
  const command = useCommand()
  const workflow = status?.available ? status : null
  const session = workflow?.workflow === "collect" ? workflow : null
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
  const phase = session?.input_phase || progress.find(({ id }) => id === "collection")?.phase || progress.at(-1)?.phase || ""
  const phaseLabel = session ? phases[session.state] || phases[phase] || "Running" : "Standby"
  const description = session
    ? [...new Set([session.input_detail, session.status_line].filter(Boolean))].join(" · ")
    : workflow ? "" : "Waiting for the local Operator Session."
  const record = session?.input_phase === "recording" ? "save" : "start"

  function send(action: string) {
    if (!allowed || !session || (action !== "stop" && !actions.has(action))) return
    void command.run(async () => {
      const prompt = confirmations[action]
      if (prompt && !(await confirm(prompt))) return
      await json("/api/action", { values: { action, run_id: session.run_id, revision: session.input_revision } })
      setAccepted(inputGate(session))
      command.setMessage({ text: "Action accepted" })
    })
  }

  return (
    <section className="workspace-section" aria-label="Collection">
      <header className="section-heading">
        <h2>Collection</h2>
        <div className="row">
          <Status tone={tones[phaseLabel]}>{phaseLabel}</Status>
          {!workflow?.active && (
            <CollectionSetup disabled={!enabled || !workflow || submitted === revision}
              onStarted={() => { setSubmitted(revision); command.setMessage(undefined) }} />
          )}
        </div>
      </header>
      <div className="collection-body">
        {session && <h3>{session.name || "Collection session"}</h3>}
        {description && <p className="muted">{description}</p>}
        {progress.length > 0 && (
          <dl className="progress-list">{progress.map(({ id, label, current, total, detail, phase }) => (
            <div key={id}><dt>{label}</dt><dd>{[
              current === null ? "" : total === null ? current : `${current} / ${total}`,
              detail || phase,
            ].filter((value) => value !== "").join(" · ")}</dd></div>
          ))}</dl>
        )}
        <div className="collection-actions">
          <Button size="sm" disabled={!allowed || !actions.has(record)} onClick={() => send(record)}>
            {phase === "recording" ? "Stop & save" : "Start recording"}
          </Button>
          <Button size="sm" variant="secondary" disabled={!allowed || !actions.has("save_without_reset")} onClick={() => send("save_without_reset")}>Save &amp; keep pose</Button>
          <Button size="sm" variant="secondary" disabled={!allowed || !actions.has("reset")} onClick={() => send("reset")}>Reset position</Button>
          <Button size="sm" variant="secondary" className="danger" disabled={!allowed || !actions.has("discard")} onClick={() => send("discard")}>Discard episode</Button>
        </div>
        <div className="collection-footer">
          <Label className="check-field">
            <Switch checked={resetAfterSave} disabled={!allowed || session?.input_phase !== "ready" || !actions.has(toggleAction)}
              onCheckedChange={() => send(toggleAction)} />
            Reset after save
          </Label>
          <Button variant="ghost" className="danger" size="sm" disabled={!allowed} onClick={() => send("stop")}>End session</Button>
        </div>
        <FormMessage message={command.message} />
      </div>
    </section>
  )
}

function CollectionSetup({ disabled, onStarted }: { disabled: boolean; onStarted: () => void }) {
  const [open, setOpen] = useState(false)
  const { catalog, error, retry } = useCatalog(open)
  const command = useCommand()
  const fields = catalog?.workflows.find(({ id }) => id === "collect")?.fields
  function changeOpen(next: boolean) {
    if (command.pending && !next) return
    command.setMessage(undefined)
    setOpen(next)
  }

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogTrigger asChild><Button size="sm" disabled={disabled}>Start collection</Button></DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Start collection</DialogTitle>
          <DialogDescription>A1 and the SO-Leader may move during the startup reset.</DialogDescription>
        </DialogHeader>
        {fields?.some(({ name, options }) => name === "config" && options?.length) ? (
          <CollectionForm fields={fields} disabled={disabled || command.pending} message={command.message}
            onCancel={() => changeOpen(false)} onSubmit={(values) => void command.run(async () => {
              await json("/api/collect", { values })
              onStarted()
              setOpen(false)
            })} />
        ) : (
          <>
            {error || catalog ? (
              <FormMessage message={{ text: error || "No validated collection config is available.", error: true }} />
            ) : <p className="muted" role="status">Loading collection options…</p>}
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
      <div className="field">
        <Label htmlFor="collection-config">Collection config</Label>
        <NativeSelect id="collection-config" name="config" required value={configuration} onChange={(event) => setConfiguration(event.currentTarget.value)}>
          {configs.map(({ value, label }) => <NativeSelectOption key={value} value={value}>{label || value}</NativeSelectOption>)}
        </NativeSelect>
      </div>
      <label className="field">Experiment<Input name="experiment" list="collection-experiments" autoComplete="off" required /></label>
      <datalist id="collection-experiments">
        {experiment && fieldOptions(experiment, { config: configuration }).map(({ value, label }) => <option key={value} value={value} label={label} />)}
      </datalist>
      <label className="field">Task prompt
        <Textarea name="task" rows={3} required value={task} onChange={(event) => setTask(event.currentTarget.value)} />
      </label>
      {prompts.length > 0 && (
        <div className="field">
          <Label htmlFor="registered-prompt">Registered prompt</Label>
          <NativeSelect id="registered-prompt" defaultValue="" onChange={(event) => { if (event.currentTarget.value) setTask(event.currentTarget.value) }}>
            <NativeSelectOption value="">Choose a prompt</NativeSelectOption>
            {prompts.map(({ value, label }, index) => <NativeSelectOption key={index} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </div>
      )}
      <FormMessage message={message} />
      <DialogFooter>
        <Button type="button" variant="ghost" onClick={onCancel}>Cancel</Button>
        <Button type="submit" disabled={disabled}>Start collection</Button>
      </DialogFooter>
    </form>
  )
}
