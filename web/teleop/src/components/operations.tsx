import { useId, useLayoutEffect, useRef, useState, type FormEvent } from "react"
import { Activity, Camera, ChevronRight, Database, Download, ListChecks, RotateCcw, ScanLine, VideoOff } from "lucide-react"
import { FormMessage, Status, type Confirm } from "@/components/feedback"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select"
import { json, useCommand, usePoll } from "@/lib/api"
import { fieldOptions, type useCatalog } from "@/lib/catalog"
import { inputGate, type FieldValue, type FormValues, type WorkflowField, type WorkflowForm, type WorkflowStatus } from "@/lib/contracts"

type Request = { path: string; values: object; description?: string; title: string }

const operationLabels = {
  hardware: { label: "Hardware check", action: "Run check", icon: ScanLine },
  reset: { label: "Reset robot", action: "Reset", icon: RotateCcw },
  "dataset-doctor": { label: "Check dataset", action: "Run dataset check", icon: Database },
  "export-v21": { label: "Export dataset", action: "Export v2.1", icon: Download },
  evaluate: { label: "Model evaluation", action: "Start evaluation", icon: Activity },
  batch: { label: "Batch evaluation", action: "Start batch evaluation", icon: ListChecks },
} as const
type Operation = keyof typeof operationLabels
const stateLabels: Record<string, string> = {
  idle: "Idle", running: "Running", stopping: "Stopping", waiting_for_input: "Waiting for input",
  succeeded: "Completed", failed: "Failed", stopped: "Stopped",
}
const fieldLabels: Record<string, string> = {
  config: "Configuration", pose: "Target pose", model: "Model", task: "Evaluation task",
  experiment: "Experiment name", scene_note: "Scene notes", resume: "Resume from last attempt",
}

export function Operations({ active, confirm, registry }: {
  active: boolean
  confirm: Confirm
  registry: ReturnType<typeof useCatalog>
}) {
  const { catalog, error: catalogError, retry } = registry
  const { value: snapshot, error } = usePoll<WorkflowStatus>("/api/status", 750, active)
  const [selection, setSelection] = useState("")
  const [accepted, setAccepted] = useState("")
  const command = useCommand()
  const enabled = !!snapshot?.control_enabled && !command.pending
  const startKey = snapshot ? `start:${snapshot.run_id}` : ""
  const running = snapshot?.active && snapshot.state !== "stopping" ? snapshot : null
  const form = catalog?.workflows.find(({ id }) => id === selection)

  function run(request: Request, key: string) {
    if (!enabled || accepted === key) return
    void command.run(async () => {
      if (request.description && !(await confirm({ title: request.title, description: request.description, action: request.title }))) return
      await json(request.path, { values: request.values })
      setAccepted(key)
    })
  }

  const unavailable = !enabled || !!snapshot?.active || accepted === startKey
  const log = snapshot?.logs.join("\n") ?? ""
  return (
    <div className="operations-grid">
      <div className="workspace-column">
        <section className="workspace-section" aria-label="Tools">
          <header className="section-heading"><h2>Tools</h2></header>
          <div className="section-body field-form">
            <div className="tool-list">
              {catalog?.workflows.filter(({ id }) => Object.hasOwn(operationLabels, id)).map(({ id }) => {
                const { label, icon: Icon } = operationLabels[id as Operation]
                return <Button key={id} variant="ghost" aria-pressed={id === selection} onClick={() => setSelection(selection === id ? "" : id)}>
                  <Icon />{label}<ChevronRight className="tool-arrow" />
                </Button>
              })}
            </div>
            {catalogError && <Button variant="secondary" size="sm" onClick={retry}>Reload tools</Button>}
            {!catalog && !catalogError && <p className="muted">Loading tools…</p>}
            {form && <WorkflowFields key={form.id} form={form} disabled={unavailable} onSubmit={(values) => {
              const title = operationLabels[form.id as Operation].label
              const moves = ["reset", "evaluate", "batch"].includes(form.id)
              run({
                path: "/api/start", title, values: { workflow: form.id, values },
                description: moves ? "The arm will move. Clear the work area before continuing." : form.confirm,
              }, startKey)
            }} />}
          </div>
        </section>
        <section className="workspace-section" aria-label="Cameras">
          <header className="section-heading"><h2>Cameras</h2></header>
          <div className="section-body workflow-actions">
            {catalog?.camera_controls.map(({ workflow, values }) => {
              const stopping = values.action === "stop"
              const title = stopping ? "Stop cameras" : "Start cameras"
              return <Button key={title} variant="secondary" size="sm" disabled={unavailable} onClick={() => run({
                path: "/api/start", title, values: { workflow, values }, description: stopping ? "Stop the front and wrist camera feeds." : undefined,
              }, startKey)}>{stopping ? <VideoOff /> : <Camera />}{title}</Button>
            })}
          </div>
        </section>
      </div>
      <section className="workspace-section activity" aria-label="Activity">
        <header className="section-heading">
          <h2>Activity</h2>
          <Status tone={error || snapshot?.state === "failed" ? "error" : snapshot?.active ? "ok" : "neutral"}>
            {snapshot ? stateLabels[snapshot.state] ?? snapshot.state : error ? "Unavailable" : "Connecting"}
          </Status>
        </header>
        <div className="section-body field-form">
          {(snapshot?.status_line || snapshot?.name) && <p>{snapshot.status_line || snapshot.name}</p>}
          {running && (
            <div className="workflow-actions">
              {running.workflow !== "collect" && running.input_actions.map(({ id, label, tone }) => (
                <Button variant={tone === "primary" ? "default" : "secondary"} className={tone === "danger" ? "danger" : ""}
                  key={id} size="sm" disabled={!enabled || accepted === inputGate(running)} onClick={() => run({
                    path: "/api/input", title: label, description: tone === "danger" ? `Run ${label}?` : undefined,
                    values: { action: id, run_id: running.run_id, input_revision: running.input_revision },
                  }, inputGate(running))}>{label}</Button>
              ))}
              <Button variant="secondary" className="danger" size="sm" disabled={!enabled || accepted === `stop:${running.run_id}`}
                onClick={() => run({
                  path: "/api/stop", title: "Stop operation", description: "Stop the current operation and the services it started.", values: { run_id: running.run_id },
                }, `stop:${running.run_id}`)}>Stop operation</Button>
            </div>
          )}
          <FormMessage message={error ? { text: error, error: true } : command.message} />
          {log && <details className="progress-details" open={snapshot?.state === "failed" || undefined}>
            <summary>Operation log</summary>
            <WorkflowLog log={log} />
          </details>}
        </div>
      </section>
    </div>
  )
}

function initialFieldValue(field: WorkflowField): FieldValue {
  if (field.type === "checkbox") return field.default === true
  return typeof field.default === "string" ? field.default : ""
}

function selectValues(fields: WorkflowField[], values: FormValues) {
  for (const field of fields) {
    if (field.type === "select" && !fieldOptions(field, values).some(({ value }) => value === values[field.name])) {
      values[field.name] = ""
    }
  }
  return values
}

function WorkflowFields({ form, disabled, onSubmit }: { form: WorkflowForm; disabled: boolean; onSubmit: (values: FormValues) => void }) {
  const [values, setValues] = useState<FormValues>(() => selectValues(form.fields, Object.fromEntries(
    form.fields.map((field) => [field.name, initialFieldValue(field)]),
  )))

  function submit(event: FormEvent) {
    event.preventDefault()
    if (disabled) return
    const payload: FormValues = {}
    for (const { name, required } of form.fields) {
      const raw = values[name]
      const value = typeof raw === "string" ? raw.trim() : raw
      if (typeof value === "boolean" || value || required) payload[name] = value
    }
    onSubmit(payload)
  }

  return (
    <form className="field-form tool-form" onSubmit={submit}>
      {form.fields.filter((field) => !(field.type === "select" && field.options?.length === 1
        && !field.depends_on && values[field.name] === field.options[0].value)).map((field) => (
        <WorkflowControl key={field.name} field={field} values={values}
          onChange={(value) => setValues((current) => selectValues(form.fields, { ...current, [field.name]: value }))} />
      ))}
      <Button type="submit" disabled={disabled}>{operationLabels[form.id as Operation].action}</Button>
    </form>
  )
}

function WorkflowControl({ field, values, onChange }: { field: WorkflowField; values: FormValues; onChange: (value: FieldValue) => void }) {
  const { name, type, required, placeholder } = field
  const label = fieldLabels[name] ?? field.label
  const value = values[name]
  const options = fieldOptions(field, values)
  const id = useId()
  const listId = `${id}-options`
  if (type === "checkbox") {
    return <Label className="check-field"><Checkbox checked={value === true} onCheckedChange={(next) => onChange(next === true)} />{label}</Label>
  }
  return (
    <div className="field">
      <Label htmlFor={id}>{label}</Label>
      {type === "select" ? (
        <NativeSelect id={id} name={name} required={required} value={String(value)} onChange={(event) => onChange(event.currentTarget.value)}>
          {!options.some(({ value }) => value === "") && <NativeSelectOption value="">Select an option</NativeSelectOption>}
          {options.map(({ value, label }) => <NativeSelectOption key={value} value={value}>{label || value}</NativeSelectOption>)}
        </NativeSelect>
      ) : <Input id={id} name={name} required={required} placeholder={placeholder} value={String(value)}
        onChange={(event) => onChange(event.currentTarget.value)} list={type === "combobox" ? listId : undefined} />}
      {type === "combobox" && <datalist id={listId}>{options.map(({ value, label }) => <option key={value} value={value} label={label} />)}</datalist>}
    </div>
  )
}

function WorkflowLog({ log }: { log: string }) {
  const ref = useRef<HTMLPreElement>(null)
  const follow = useRef(true)
  useLayoutEffect(() => {
    if (follow.current && ref.current) ref.current.scrollTop = ref.current.scrollHeight
  }, [log])
  return <pre className="log-view" aria-label="Operation log" ref={ref} onScroll={({ currentTarget: element }) => {
    follow.current = element.scrollHeight - element.scrollTop <= element.clientHeight + 16
  }}>{log}</pre>
}
