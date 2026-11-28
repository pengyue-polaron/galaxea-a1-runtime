import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { Maximize, Minimize, VideoOff } from "lucide-react"
import { Collection } from "@/components/collection"
import { Status, type Confirm, type Tone } from "@/components/feedback"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { CameraName, Diagnostic, Telemetry, Transform } from "@/lib/contracts"

const systemTheme = window.matchMedia("(prefers-color-scheme: dark)")
export function subscribeTheme(update: () => void) {
  systemTheme.addEventListener("change", update)
  return () => systemTheme.removeEventListener("change", update)
}
export const isDark = () => systemTheme.matches

export function Overview({ telemetry, active, confirm }: { telemetry: Telemetry | null; active: boolean; confirm: Confirm }) {
  return (
    <div className="overview-grid">
      <div className="workspace-column">
        {(["front", "wrist"] as const).map((camera) => (
          <Camera key={camera} name={camera} live={telemetry?.cameras[camera] === true}
            online={telemetry?.devices[camera]} active={active} />
        ))}
      </div>
      <div className="workspace-column">
        <dl className="device-bar" aria-label="Robot feedback">
          <div><dt>SO-Leader</dt><dd><DeviceStatus online={telemetry?.devices.leader} title="Recent valid reads from the Teleop process" /></dd></div>
          <div><dt>A1 follower</dt><dd><DeviceStatus online={telemetry?.devices.follower} title="Recent valid A1 joint feedback" /></dd></div>
        </dl>
        <Collection status={telemetry?.workflow} enabled={telemetry?.control_enabled === true} confirm={confirm} />
        <Inspector telemetry={telemetry} active={active} />
      </div>
    </div>
  )
}

function DeviceStatus({ online, title }: { online?: boolean | null; title: string }) {
  return <Status tone={online ? "ok" : "neutral"} title={title}>{online ? "Online" : online === false ? "No feedback" : "Unknown"}</Status>
}

function Camera({ name, live, online, active }: { name: CameraName; live: boolean; online?: boolean | null; active: boolean }) {
  const title = name === "front" ? "Front camera" : "Wrist camera"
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
            title={online && !live ? "Camera driver online; waiting for the paired preview" : undefined}>
            {live && !streamError ? "Live" : online ? "Online" : online === false ? "No signal" : "Unknown"}
          </Status>
          {document.fullscreenEnabled && (
            <Button variant="ghost" size="icon-sm" aria-label={full ? "Exit fullscreen" : `Expand ${name} camera`}
              title={full ? "Exit fullscreen" : "Expand"} onClick={() => void toggleFullscreen()}>
              {full ? <Minimize /> : <Maximize />}
            </Button>
          )}
        </div>
      </header>
      <div className="camera-frame">
        {stream && !streamError ? (
          <img key={attempt} src={`/camera/${name}`} alt={`Live ${name} camera`} onError={() => setStreamError(true)} />
        ) : (
          <p><VideoOff aria-hidden="true" size={18} />{stream && streamError ? "Reconnecting to preview" : `Waiting for ${name} camera`}</p>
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
        <TabsList variant="line" aria-label="Robot inspection">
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
        {frames.length === 0 && <p className="inline-empty">No live transforms</p>}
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
