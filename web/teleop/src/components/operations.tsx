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
  hardware: { label: "检查硬件", action: "开始检查", icon: ScanLine },
  reset: { label: "机械臂复位", action: "复位", icon: RotateCcw },
  "dataset-doctor": { label: "检查数据集", action: "检查数据", icon: Database },
  "export-v21": { label: "导出数据集", action: "导出 v2.1", icon: Download },
  evaluate: { label: "模型评估", action: "开始评估", icon: Activity },
  batch: { label: "批量评估", action: "开始批量评估", icon: ListChecks },
} as const
type Operation = keyof typeof operationLabels
const stateLabels: Record<string, string> = {
  idle: "空闲", running: "进行中", stopping: "正在停止", waiting_for_input: "等待操作",
  succeeded: "已完成", failed: "失败", stopped: "已停止",
}
const fieldLabels: Record<string, string> = {
  config: "配置", pose: "目标位置", model: "模型", task: "评估任务",
  experiment: "实验名", scene_note: "现场备注", resume: "从上次进度继续",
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
        <section className="workspace-section" aria-label="相机">
          <header className="section-heading"><h2>相机</h2></header>
          <div className="section-body workflow-actions">
            {catalog?.camera_controls.map(({ workflow, values }) => {
              const stopping = values.action === "stop"
              const title = stopping ? "停止相机" : "启动相机"
              return <Button key={title} variant="secondary" size="sm" disabled={unavailable} onClick={() => run({
                path: "/api/start", title, values: { workflow, values }, description: stopping ? "前置和腕部相机的实时画面将关闭。" : undefined,
              }, startKey)}>{stopping ? <VideoOff /> : <Camera />}{title}</Button>
            })}
          </div>
        </section>
        <section className="workspace-section" aria-label="工具">
          <header className="section-heading"><h2>工具</h2></header>
          <div className="section-body field-form">
            <div className="tool-list">
              {catalog?.workflows.filter(({ id }) => Object.hasOwn(operationLabels, id)).map(({ id }) => {
                const { label, icon: Icon } = operationLabels[id as Operation]
                return <Button key={id} variant="ghost" aria-pressed={id === selection} onClick={() => setSelection(selection === id ? "" : id)}>
                  <Icon />{label}<ChevronRight className="tool-arrow" />
                </Button>
              })}
            </div>
            {catalogError && <Button variant="secondary" size="sm" onClick={retry}>重新加载工具</Button>}
            {!catalog && !catalogError && <p className="muted">正在加载工具…</p>}
            {form && <WorkflowFields key={form.id} form={form} disabled={unavailable} onSubmit={(values) => {
              const title = operationLabels[form.id as Operation].label
              const moves = ["reset", "evaluate", "batch"].includes(form.id)
              run({
                path: "/api/start", title, values: { workflow: form.id, values },
                description: moves ? "机械臂将移动，请确认操作区域已清空。" : form.confirm,
              }, startKey)
            }} />}
          </div>
        </section>
      </div>
      <section className="workspace-section activity" aria-label="运行状态">
        <header className="section-heading">
          <h2>运行状态</h2>
          <Status tone={error || snapshot?.state === "failed" ? "error" : snapshot?.active ? "ok" : "neutral"}>
            {snapshot ? stateLabels[snapshot.state] ?? snapshot.state : error ? "不可用" : "连接中"}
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
                  path: "/api/stop", title: "停止操作", description: "将结束当前操作并关闭它启动的服务。", values: { run_id: running.run_id },
                }, `stop:${running.run_id}`)}>停止操作</Button>
            </div>
          )}
          <FormMessage message={error ? { text: error, error: true } : command.message} />
          {log && <details className="progress-details" open={snapshot?.state === "failed" || undefined}>
            <summary>运行日志</summary>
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
          {!options.some(({ value }) => value === "") && <NativeSelectOption value="">请选择</NativeSelectOption>}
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
  return <pre className="log-view" aria-label="运行日志" ref={ref} onScroll={({ currentTarget: element }) => {
    follow.current = element.scrollHeight - element.scrollTop <= element.clientHeight + 16
  }}>{log}</pre>
}
