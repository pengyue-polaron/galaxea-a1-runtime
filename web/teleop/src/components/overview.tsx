import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { Maximize, Minimize, Video, VideoOff } from "lucide-react"
import { Collection } from "@/components/collection"
import { FormMessage, Status, type Confirm, type Tone } from "@/components/feedback"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { json, useCommand, usePoll } from "@/lib/api"
import type { useCatalog } from "@/lib/catalog"
import type { ArmPresence, CameraName, Diagnostic, Telemetry, Transform } from "@/lib/contracts"

const systemTheme = window.matchMedia("(prefers-color-scheme: dark)")
export function subscribeTheme(update: () => void) {
  systemTheme.addEventListener("change", update)
  return () => systemTheme.removeEventListener("change", update)
}
export const isDark = () => systemTheme.matches

const cameraLabels: Record<CameraName, string> = { front: "Agent View", wrist: "Wrist View" }

export function Overview({ telemetry, active, registry, confirm, openOperations }: {
  telemetry: Telemetry | null
  active: boolean
  registry: ReturnType<typeof useCatalog>
  confirm: Confirm
  openOperations: () => void
}) {
  const [showDiagnostics, setShowDiagnostics] = useState(false)

  return (
    <div className="collection-page">
      <header className="page-heading">
        <h1>Collection</h1>
        <ArmStatus telemetry={telemetry} active={active} />
      </header>
      <div className="overview-grid">
        <Collection status={telemetry?.workflow} enabled={telemetry?.control_enabled === true}
          registry={registry} confirm={confirm} openOperations={openOperations} />
        <div className="capture-preview">
          <section aria-label="Camera views">
            <CameraControls telemetry={telemetry} registry={registry} openOperations={openOperations} />
            <div className="camera-previews">
              {(["front", "wrist"] as const).map((camera) => (
                <Camera key={camera} name={camera} live={telemetry?.cameras[camera] === true}
                  online={telemetry?.devices[camera]} active={active} />
              ))}
            </div>
          </section>
          <details className="preview-diagnostics" onToggle={(event) => setShowDiagnostics(event.currentTarget.open)}>
            <summary>Diagnostics &amp; 3D view</summary>
            {showDiagnostics && <Inspector telemetry={telemetry} active={active} />}
          </details>
        </div>
      </div>
    </div>
  )
}

function ArmStatus({ telemetry, active }: { telemetry: Telemetry | null; active: boolean }) {
  const { value: presence } = usePoll<ArmPresence>("/api/devices", 1500, active)

  return (
    <dl className="device-bar" aria-label="Arm status">
      {(["leader", "follower"] as const).map((arm) => (
        <div key={arm}>
          <dt>{arm === "leader" ? "SO Leader" : "A1 Follower"}</dt>
          <dd><Status tone={presence?.[arm] ? "ok" : "neutral"}>
            {presence?.[arm] === true ? "USB detected" : presence?.[arm] === false ? "USB missing" : "USB unknown"}
          </Status></dd>
          <dd><Status tone={telemetry?.devices[arm] ? "ok" : "neutral"}>
            {telemetry?.devices[arm] === true ? "Live feedback" : telemetry?.devices[arm] === false ? "No feedback" : "Feedback unknown"}
          </Status></dd>
        </div>
      ))}
    </dl>
  )
}

function CameraControls({ telemetry, registry, openOperations }: {
  telemetry: Telemetry | null
  registry: ReturnType<typeof useCatalog>
  openOperations: () => void
}) {
  const command = useCommand()
  const [submitted, setSubmitted] = useState("")
  const workflow = telemetry?.workflow.available ? telemetry.workflow : null
  const run = workflow ? `${workflow.run_id}:${workflow.revision}` : ""
  const busy = !telemetry?.control_enabled || !workflow || command.pending || run === submitted
  const startCamera = registry.catalog?.camera_controls.find(({ values }) => values.action === "start")
  const showStartCamera = startCamera && !workflow?.active && !(telemetry?.cameras.front && telemetry.cameras.wrist)
  const deviceFailure = workflow?.state === "failed" && ["driver", "camera"].includes(workflow.workflow)
  const updating = workflow?.active && workflow.workflow === "camera"

  if (!showStartCamera && !deviceFailure && !updating && !command.message) return null
  return (
    <div className="device-actions">
      {showStartCamera && <Button variant="secondary" size="sm" disabled={busy} onClick={() => void command.run(async () => {
        await json("/api/start", { values: { workflow: startCamera.workflow, values: startCamera.values } })
        setSubmitted(run)
      })}><Video />Start cameras</Button>}
      {updating && <Status role="status">Updating cameras</Status>}
      {deviceFailure && <Button variant="ghost" className="danger" size="sm" onClick={openOperations}>View device error</Button>}
      <FormMessage message={command.message} />
    </div>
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
            title={online && !live ? "Camera connected, waiting for synchronized frames" : undefined}>
            {live && !streamError ? "Live" : online ? "Connected" : online === false ? "No signal" : "Unknown"}
          </Status>
          {document.fullscreenEnabled && (
            <Button variant="ghost" size="icon-sm" aria-label={full ? "Exit full screen" : `Expand ${title}`}
              title={full ? "Exit full screen" : "Full screen"} onClick={() => void toggleFullscreen()}>
              {full ? <Minimize /> : <Maximize />}
            </Button>
          )}
        </div>
      </header>
      <div className="camera-frame">
        {stream && !streamError ? (
          <img key={attempt} src={`/camera/${name}`} alt={`${title} live feed`} onError={() => setStreamError(true)} />
        ) : (
          <p><VideoOff aria-hidden="true" size={18} />{stream && streamError ? "Reconnecting" : "Waiting for camera feed"}</p>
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
        <TabsList variant="line" aria-label="Device diagnostics">
          <TabsTrigger value="diagnostics">Diagnostics</TabsTrigger>
          <TabsTrigger value="model">3D &amp; TF</TabsTrigger>
        </TabsList>
        {tab === "model" && <Status tone={telemetry?.robot_live ? "ok" : "neutral"}>{telemetry?.robot_live ? "Joint feedback live" : "No joint feedback"}</Status>}
      </header>
      <TabsContent value="diagnostics" forceMount><Diagnostics items={telemetry?.diagnostics ?? []} /></TabsContent>
      <TabsContent value="model">{active && <Model frames={telemetry?.transforms ?? []} />}</TabsContent>
    </Tabs>
  )
}

const diagnosticTones: Tone[] = ["ok", "warning", "error", "error"]
const levels = ["OK", "Warning", "Error", "Stale"]

function Diagnostics({ items }: { items: Diagnostic[] }) {
  const [selection, setSelection] = useState("A1/Relay")
  const selected = items.find(({ name }) => name === selection) ?? items[0]
  if (!selected) return <p className="inline-empty">Waiting for diagnostics</p>
  const sorted = [...items].sort((a, b) => b.level - a.level || a.name.localeCompare(b.name))

  return (
    <div className="diagnostics">
      <div className="diagnostic-list" aria-label="Diagnostics">
        {sorted.map(({ name, level }) => (
          <Button key={name} variant="ghost" size="sm" aria-pressed={name === selected.name} onClick={() => setSelection(name)}>
            <Status tone={diagnosticTones[level]}>{name.replace(/^A1\//, "")}</Status>
          </Button>
        ))}
      </div>
      <section className="diagnostic-detail" aria-label={selected.name}>
        <h3>{selected.name}</h3>
        <p data-tone={diagnosticTones[selected.level]}>{levels[selected.level] || "Unknown"} · {selected.message}</p>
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
      <iframe className="model-frame" title="A1 3D model" src={`/model/?${query}`} />
      <details className="transforms">
        <summary>TF frames <span className="muted">{frames.length || ""}</span></summary>
        {frames.length === 0 && <p className="inline-empty">No transforms available</p>}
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
