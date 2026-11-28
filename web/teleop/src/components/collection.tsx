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
import { fieldOptions, type useCatalog } from "@/lib/catalog"
import { inputGate, type CollectionStatus, type WorkflowField } from "@/lib/contracts"

const phases: Record<string, { label: string; tone?: Tone }> = {
  ready: { label: "已就绪", tone: "ok" },
  preparing: { label: "准备录制" },
  recording: { label: "正在录制", tone: "error" },
  saving: { label: "正在保存" },
  discarding: { label: "正在丢弃" },
  resetting: { label: "正在复位" },
  stopping: { label: "正在结束" },
  stopped: { label: "已结束" },
  succeeded: { label: "已完成", tone: "ok" },
  completed: { label: "已完成", tone: "ok" },
  failed: { label: "启动或采集失败", tone: "error" },
}

const confirmations: Record<string, Parameters<Confirm>[0]> = {
  reset: { title: "回到起始位置", description: "机械臂将移动到采集起始位置。", action: "复位" },
  discard: { title: "丢弃本条录制", description: "本条录制不会保存，机械臂将回到采集起始位置。", action: "丢弃本条" },
  stop: { title: "结束采集", description: "将停止本次采集并关闭它启动的驱动。", action: "结束采集" },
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
  const display = session ? phases[session.state] || phases[phase] || { label: "正在启动" } : null
  const saving = session?.input_phase === "recording"
  const primary = saving ? "save" : "start"
  const resetPending = session?.active && actions.has(toggleAction)
  const secondary = session?.active ? [
    { id: "save_without_reset", label: "保存并保持姿势" },
    { id: "reset", label: "回到起始位置" },
    { id: "discard", label: "丢弃本条", danger: true },
  ].filter(({ id }) => actions.has(id)) : []
  const starting = revision !== null && submitted === revision
  const occupied = workflow?.active && !session
  const title = session?.active ? session.name.replace(/^collect:/, "") || "正在采集" : "新建采集"

  function send(action: string) {
    if (!allowed || !session || (action !== "stop" && !actions.has(action))) return
    void command.run(async () => {
      const prompt = action === "stop" && saving
        ? { ...confirmations.stop, description: "本条录制尚未保存。结束后会关闭本次采集启动的驱动。" }
        : confirmations[action]
      if (prompt && !(await confirm(prompt))) return
      await json("/api/action", { values: { action, run_id: session.run_id, revision: session.input_revision } })
      setAccepted(inputGate(session))
    })
  }

  return (
    <section className="collection-section" aria-label="数据采集">
      <header className="collection-heading">
        <h2>{title}</h2>
        {display && <Status role="status" tone={display.tone}>{display.label}</Status>}
      </header>
      <div className="collection-body">
        {session?.active ? (
          <>
            {episode?.current != null && <p className="episode-count">第 <strong>{episode.current}</strong> 条录制</p>}
            {actions.has(primary) && (
              <Button className="collection-primary" disabled={!allowed} onClick={() => send(primary)}>
                {saving ? <Save /> : <Circle />}{saving ? "保存本条" : "开始录制"}
              </Button>
            )}
            <div className="collection-footer">
              <Button variant="ghost" className="danger" size="sm" disabled={!allowed} onClick={() => send("stop")}>结束采集</Button>
              {(resetPending || secondary.length > 0) && (
                <details className="collection-more">
                  <summary>更多操作</summary>
                  <div className="collection-extra">
                    {secondary.map(({ id, label, danger }) => (
                      <Button key={id} variant="secondary" size="sm" className={danger ? "danger" : ""}
                        disabled={!allowed} onClick={() => send(id)}>{label}</Button>
                    ))}
                    {resetPending && <Label className="check-field">
                      <Switch checked={resetAfterSave} disabled={!allowed || session.input_phase !== "ready"}
                        onCheckedChange={() => send(toggleAction)} />
                      保存后自动复位
                    </Label>}
                  </div>
                </details>
              )}
            </div>
          </>
        ) : occupied ? (
          <div className="workflow-actions">
            <p className="muted">{workflow.workflow === "driver" ? "驱动正在运行，请先停止驱动。" : "有操作正在进行。"}</p>
            <Button variant="ghost" size="sm" onClick={openOperations}>查看操作 <ArrowRight /></Button>
          </div>
        ) : starting ? <p className="muted" role="status">正在启动采集…</p> : (
          <div className="collection-start">
            <p className="muted">填写实验名和操作指令，然后开始录制。</p>
            <CollectionSetup disabled={!enabled || !workflow} registry={registry}
              onStarted={() => { setSubmitted(revision); command.setMessage(undefined) }} />
            {workflow && !enabled && <p className="muted">当前为只读模式。</p>}
            {!workflow && <p className="muted">操作服务暂不可用。</p>}
            {session?.state === "failed" && <Button variant="ghost" size="sm" onClick={openOperations}>查看失败原因 <ArrowRight /></Button>}
          </div>
        )}
        {progress.length > 0 && session?.active && (
          <details className="progress-details">
            <summary>采集进度</summary>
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

function CollectionSetup({ disabled, registry, onStarted }: {
  disabled: boolean
  registry: ReturnType<typeof useCatalog>
  onStarted: () => void
}) {
  const [open, setOpen] = useState(false)
  const { catalog, error, retry } = registry
  const command = useCommand()
  const fields = catalog?.workflows.find(({ id }) => id === "collect")?.fields
  function changeOpen(next: boolean) {
    if (command.pending && !next) return
    command.setMessage(undefined)
    setOpen(next)
  }

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogTrigger asChild><Button className="collection-primary" disabled={disabled}><Plus />开始新采集</Button></DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>新建采集</DialogTitle>
          <DialogDescription>启动时机械臂和主控会复位。请先清空操作区域。</DialogDescription>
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
              <FormMessage message={{ text: error || "没有可用的采集配置。", error: true }} />
            ) : <p className="muted" role="status">正在读取采集配置…</p>}
            <DialogFooter>
              {error && <Button variant="secondary" onClick={retry}>重试</Button>}
              <Button variant="ghost" onClick={() => changeOpen(false)}>取消</Button>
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
      <label className="field">实验名<Input name="experiment" list="collection-experiments" autoComplete="off"
        placeholder={experiment?.placeholder} required /></label>
      <datalist id="collection-experiments">
        {experiment && fieldOptions(experiment, { config: configuration }).map(({ value, label }) => <option key={value} value={value} label={label} />)}
      </datalist>
      <label className="field">操作指令
        <Textarea name="task" rows={3} required value={task} onChange={(event) => setTask(event.currentTarget.value)}
          placeholder="例：把红色积木放进托盘" />
      </label>
      {prompts.length > 0 && (
        <div className="field">
          <Label htmlFor="registered-prompt">已注册任务</Label>
          <NativeSelect id="registered-prompt" defaultValue="" onChange={(event) => { if (event.currentTarget.value) setTask(event.currentTarget.value) }}>
            <NativeSelectOption value="">选择指令</NativeSelectOption>
            {prompts.map(({ value, label }, index) => <NativeSelectOption key={index} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </div>
      )}
      {configs.length > 1 ? (
        <details className="progress-details">
          <summary>采集配置</summary>
          <NativeSelect name="config" aria-label="采集配置" required value={configuration} onChange={(event) => setConfiguration(event.currentTarget.value)}>
            {configs.map(({ value, label }) => <NativeSelectOption key={value} value={value}>{label || value}</NativeSelectOption>)}
          </NativeSelect>
        </details>
      ) : <input type="hidden" name="config" value={configuration} />}
      <FormMessage message={message} />
      <DialogFooter>
        <Button type="button" variant="ghost" onClick={onCancel}>取消</Button>
        <Button type="submit" disabled={disabled}>启动并复位</Button>
      </DialogFooter>
    </form>
  )
}
