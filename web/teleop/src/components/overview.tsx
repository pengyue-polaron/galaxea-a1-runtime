import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { Maximize, Minimize, Power, Video, VideoOff } from "lucide-react"
import { Collection } from "@/components/collection"
import { FormMessage, Status, type Confirm, type Tone } from "@/components/feedback"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { json, useCommand } from "@/lib/api"
import type { useCatalog } from "@/lib/catalog"
import type { CameraName, Diagnostic, Telemetry, Transform } from "@/lib/contracts"

const systemTheme = window.matchMedia("(prefers-color-scheme: dark)")
export function subscribeTheme(update: () => void) {
  systemTheme.addEventListener("change", update)
  return () => systemTheme.removeEventListener("change", update)
}
export const isDark = () => systemTheme.matches

const cameraLabels: Record<CameraName, string> = { front: "前置相机", wrist: "腕部相机" }

export function Overview({ telemetry, active, registry, confirm, openOperations }: {
  telemetry: Telemetry | null
  active: boolean
  registry: ReturnType<typeof useCatalog>
  confirm: Confirm
  openOperations: () => void
}) {
  return (
    <div className="collection-page">
      <DeviceControls telemetry={telemetry} registry={registry} confirm={confirm} openOperations={openOperations} />
      <div className="overview-grid">
        <div className="camera-previews">
          {(["front", "wrist"] as const).map((camera) => (
            <Camera key={camera} name={camera} live={telemetry?.cameras[camera] === true}
              online={telemetry?.devices[camera]} active={active} />
          ))}
        </div>
        <Collection status={telemetry?.workflow} enabled={telemetry?.control_enabled === true}
          registry={registry} confirm={confirm} openOperations={openOperations} />
        <Inspector telemetry={telemetry} active={active} />
      </div>
    </div>
  )
}

function DeviceControls({ telemetry, registry, confirm, openOperations }: {
  telemetry: Telemetry | null
  registry: ReturnType<typeof useCatalog>
  confirm: Confirm
  openOperations: () => void
}) {
  const command = useCommand()
  const [submitted, setSubmitted] = useState("")
  const workflow = telemetry?.workflow.available ? telemetry.workflow : null
  const driver = workflow?.active && workflow.workflow === "driver" ? workflow : null
  const run = workflow ? `${workflow.run_id}:${workflow.revision}` : ""
  const busy = !telemetry?.control_enabled || !workflow || command.pending || run === submitted
  const driverConfig = registry.catalog?.workflows.find(({ id }) => id === "driver")?.fields
    .find(({ name }) => name === "config")?.default
  const startCamera = registry.catalog?.camera_controls.find(({ values }) => values.action === "start")
  const showStartCamera = startCamera && !workflow?.active && !(telemetry?.cameras.front && telemetry.cameras.wrist)
  const deviceFailure = workflow?.state === "failed" && ["driver", "camera"].includes(workflow.workflow)
  const follower = telemetry?.devices.follower
  const leader = telemetry?.devices.leader

  function toggleDriver() {
    if (busy) return
    void command.run(async () => {
      if (driver) {
        await json("/api/stop", { values: { run_id: driver.run_id } })
      } else {
        if (workflow?.active || typeof driverConfig !== "string") return
        if (!(await confirm({ title: "启动 A1 驱动", description: "请确认机械臂已上电，操作区域已清空。", action: "启动驱动" }))) return
        await json("/api/start", { values: { workflow: "driver", values: { config: driverConfig } } })
      }
      setSubmitted(run)
    })
  }

  return (
    <section className="device-controls" aria-label="设备">
      <dl className="device-bar" aria-label="设备状态">
        <div><dt>主控 Leader</dt><dd><Status tone={leader ? "ok" : "neutral"}>{leader ? "已连接" : leader === false ? "无反馈" : "未检测"}</Status></dd></div>
        <div><dt>机械臂 Follower</dt><dd><Status tone={follower ? "ok" : "neutral"}>
          {follower ? "已连接" : driver?.state === "stopping" ? "正在停止" : driver ? "等待反馈" : follower === false ? "无反馈" : "未检测"}
        </Status></dd></div>
      </dl>
      <div className="device-actions">
        {showStartCamera && <Button variant="ghost" size="sm" disabled={busy} onClick={() => void command.run(async () => {
          await json("/api/start", { values: { workflow: startCamera.workflow, values: startCamera.values } })
          setSubmitted(run)
        })}><Video />启动相机</Button>}
        {(driver || !workflow?.active && follower !== true && typeof driverConfig === "string") && (
          <Button variant="secondary" size="sm" disabled={busy || driver?.state === "stopping"}
            onClick={toggleDriver}><Power />{driver ? "停止驱动" : "启动驱动"}</Button>
        )}
        {workflow?.active && workflow.workflow === "camera" && <Status role="status">正在操作相机</Status>}
        {deviceFailure && <Button variant="ghost" className="danger" size="sm" onClick={openOperations}>查看设备错误</Button>}
      </div>
      <FormMessage message={command.message} />
    </section>
  )
}

function Camera({ name, live, online, active }: { name: CameraName; live: boolean; online?: boolean | null; active: boolean }) {
  const title = cameraLabels[name]
  const section = useRef<HTMLElement>(null)
  const [full, setFull] = useState(false)
  const [streamError, setStreamError] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const stream = active && live
  useEffect(() => {
    if (!stream || !streamError) return
    const timer = window.setTimeout(() => {
      setAttempt((value) => value + 1)
      setStreamError(false)
    }, 1000)
    return () => window.clearTimeout(timer)
  }, [stream, streamError])
  useEffect(() => {
    function update() { setFull(document.fullscreenElement === section.current) }
    document.addEventListener("fullscreenchange", update)
    return () => document.removeEventListener("fullscreenchange", update)
  }, [])

  async function toggleFullscreen() {
    try {
      if (document.fullscreenElement === section.current) await document.exitFullscreen()
      else await section.current?.requestFullscreen()
    } catch {
      setFull(document.fullscreenElement === section.current)
    }
  }

  return (
    <section className="workspace-section camera" ref={section} aria-label={title}>
      <header className="section-heading">
        <h2>{title}</h2>
        <div className="row">
          <Status tone={live && !streamError || online ? "ok" : "neutral"}
            title={online && !live ? "相机已连接，等待同步画面" : undefined}>
            {live && !streamError ? "实时" : online ? "已连接" : online === false ? "无信号" : "未检测"}
          </Status>
          {document.fullscreenEnabled && (
            <Button variant="ghost" size="icon-sm" aria-label={full ? "退出全屏" : `放大${title}`}
              title={full ? "退出全屏" : "全屏"} onClick={() => void toggleFullscreen()}>
              {full ? <Minimize /> : <Maximize />}
            </Button>
          )}
        </div>
      </header>
      <div className="camera-frame">
        {stream && !streamError ? (
          <img key={attempt} src={`/camera/${name}`} alt={`${title}实时画面`} onError={() => setStreamError(true)} />
        ) : (
          <p><VideoOff aria-hidden="true" size={18} />{stream && streamError ? "正在重连" : "等待相机画面"}</p>
        )}
      </div>
    </section>
  )
}

function Inspector({ telemetry, active }: { telemetry: Telemetry | null; active: boolean }) {
  const [tab, setTab] = useState("diagnostics")
  return (
    <Tabs className="workspace-section inspector" value={tab} onValueChange={setTab}>
      <header className="section-heading">
        <TabsList variant="line" aria-label="设备诊断">
          <TabsTrigger value="diagnostics">诊断</TabsTrigger>
          <TabsTrigger value="model">3D 与坐标系</TabsTrigger>
        </TabsList>
        {tab === "model" && <Status tone={telemetry?.robot_live ? "ok" : "neutral"}>{telemetry?.robot_live ? "关节反馈正常" : "无关节反馈"}</Status>}
      </header>
      <TabsContent value="diagnostics" forceMount><Diagnostics items={telemetry?.diagnostics ?? []} /></TabsContent>
      <TabsContent value="model">{active && <Model frames={telemetry?.transforms ?? []} />}</TabsContent>
    </Tabs>
  )
}

const diagnosticTones: Tone[] = ["ok", "warning", "error", "error"]
const levels = ["正常", "注意", "错误", "反馈过期"]

function Diagnostics({ items }: { items: Diagnostic[] }) {
  const [selection, setSelection] = useState("A1/Relay")
  const selected = items.find(({ name }) => name === selection) ?? items[0]
  if (!selected) return <p className="inline-empty">等待诊断数据</p>
  const sorted = [...items].sort((a, b) => b.level - a.level || a.name.localeCompare(b.name))

  return (
    <div className="diagnostics">
      <div className="diagnostic-list" aria-label="诊断">
        {sorted.map(({ name, level }) => (
          <Button key={name} variant="ghost" size="sm" aria-pressed={name === selected.name} onClick={() => setSelection(name)}>
            <Status tone={diagnosticTones[level]}>{name.replace(/^A1\//, "")}</Status>
          </Button>
        ))}
      </div>
      <section className="diagnostic-detail" aria-label={selected.name}>
        <h3>{selected.name}</h3>
        <p data-tone={diagnosticTones[selected.level]}>{levels[selected.level] || "未知"} · {selected.message}</p>
        <dl className="detail-list">
          {Object.entries(selected.values).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}
        </dl>
      </section>
    </div>
  )
}

function Model({ frames }: { frames: Transform[] }) {
  const dark = useSyncExternalStore(subscribeTheme, isDark)
  const socket = new URL("/model/socket", window.location.href)
  socket.protocol = window.location.protocol === "https:" ? "wss:" : "ws:"
  const query = new URLSearchParams({ websocket: socket.href })
  if (dark) query.set("darkMode", "")
  return (
    <>
      <iframe className="model-frame" title="A1 三维模型" src={`/model/?${query}`} />
      <details className="transforms">
        <summary>坐标系 <span className="muted">{frames.length || ""}</span></summary>
        {frames.length === 0 && <p className="inline-empty">暂无坐标变换</p>}
        {frames.map(({ parent, child, static: retained, position, quaternion }) => (
          <details key={child}>
            <summary>{parent} → {child}{retained ? " · static" : ""}</summary>
            <code>XYZ (m) {position.map((value) => value.toFixed(3)).join(", ")} · Quaternion XYZW {quaternion.map((value) => value.toFixed(3)).join(", ")}</code>
          </details>
        ))}
      </details>
    </>
  )
}
