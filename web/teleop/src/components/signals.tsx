import { useEffect, useRef, useState, type CSSProperties } from "react"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select"
import { json } from "@/lib/api"
import type { SignalSample, SignalWindow, Telemetry } from "@/lib/contracts"
import { paint, signalColor, type Series } from "@/lib/plot"

const emptyWindow: SignalWindow = { joints: [], latest: 0, oldest: 0, samples: [] }

function useSignals(enabled: boolean) {
  const [data, setData] = useState<SignalWindow>(emptyWindow)
  const recent = useRef(emptyWindow)
  useEffect(() => {
    if (!enabled) {
      recent.current = emptyWindow
      setData(emptyWindow)
      return
    }
    const controller = new AbortController()
    let timer: number
    async function poll() {
      try {
        const previous = recent.current
        const update = await json<SignalWindow>(`/api/signals?after=${previous.latest}`, { signal: controller.signal })
        if (controller.signal.aborted) return
        const retained = update.latest < previous.latest || update.joints.join() !== previous.joints.join()
          ? [] : previous.samples.filter(([sequence]) => sequence >= update.oldest)
        const next = { ...update, samples: [...retained, ...update.samples] }
        recent.current = next
        setData(next)
      } catch {
        if (controller.signal.aborted) return
        recent.current = emptyWindow
        setData(emptyWindow)
      }
      timer = window.setTimeout(poll, 500)
    }
    void poll()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [enabled])
  return data
}

const jointLabels = ["Measured", "Staged", "Forwarded"]
const gripperLabels = ["Measured", "Target", "Forwarded"]
const jointDashes = [[], [6, 4], [2, 4]]
const gripperColors = [0, 2, 1]

export default function Signals({ telemetry, active }: { telemetry: Telemetry | null; active: boolean }) {
  const { joints, samples } = useSignals(active && telemetry !== null)
  const [joint, setJoint] = useState("all")
  const [jointSelection, setJointSelection] = useState([0])
  const [gripperSelection, setGripperSelection] = useState([0, 1, 2])
  const selectedJoint = joints.includes(joint) ? joint : "all"
  const indices = selectedJoint === "all" ? joints.map((_, index) => index) : [joints.indexOf(selectedJoint)]
  const jointSeries = jointSelection.flatMap((source) => indices.map((index) => ({
    color: signalColor(index), dash: jointDashes[source], values: samples.map((row) => row[2][source]?.[index]),
  })))
  const gripperSeries = gripperSelection.map((source) => ({
    color: signalColor(gripperColors[source]), dash: [], values: samples.map((row) => row[3][source]?.[0]),
  }))
  return (
    <div className="signals-grid">
      <div className="workspace-column">
        <section className="workspace-section" aria-label="Joint position">
          <header className="section-heading">
            <h2>Joint position <span className="unit">rad</span></h2>
            <NativeSelect size="sm" aria-label="Joint" value={selectedJoint} onChange={(event) => setJoint(event.currentTarget.value)}>
              <NativeSelectOption value="all">All joints</NativeSelectOption>
              {joints.map((name) => <NativeSelectOption key={name} value={name}>{name}</NativeSelectOption>)}
            </NativeSelect>
          </header>
          <div className="section-body">
            <SeriesControls labels={jointLabels} selection={jointSelection} onChange={setJointSelection} />
            <div className="joint-legend" aria-label="Joint colors">
              {joints.map((name, index) => <StatusTrace key={name} color={signalColor(index)} name={name} />)}
            </div>
            <Plot label="Joint position over time" empty="Waiting for joint feedback" samples={samples} series={jointSeries} />
          </div>
        </section>
        <section className="workspace-section" aria-label="Gripper stroke">
          <header className="section-heading"><h2>Gripper stroke <span className="unit">mm</span></h2></header>
          <div className="section-body">
            <SeriesControls labels={gripperLabels} selection={gripperSelection} onChange={setGripperSelection} />
            <Plot label="Gripper stroke over time" empty="Waiting for gripper feedback" samples={samples} series={gripperSeries} />
          </div>
        </section>
        <section className="workspace-section" aria-label="Leader positions">
          <header className="section-heading"><h2>SO Leader</h2></header>
          <div className="section-body">
            {telemetry?.leader_positions ? (
              <dl className="position-list">
                {Object.entries(telemetry.leader_positions).map(([name, value]) => (
                  <div key={name}><dt>{name.replace(/\.pos$/, "").replace(/^joint(\d+)$/, (_, index) => `Joint ${Number(index) + 1}`)}</dt>
                    <dd>{value.toFixed(1)}{name === "gripper.pos" ? "%" : "°"}</dd>
                  </div>
                ))}
              </dl>
            ) : <p className="muted">Waiting for leader feedback</p>}
          </div>
        </section>
      </div>
      <Logs telemetry={telemetry} />
    </div>
  )
}

function StatusTrace({ color, name }: { color: string; name: string }) {
  return <span style={{ "--trace": `var(${color})` } as CSSProperties}>{name}</span>
}

function SeriesControls({ labels, selection, onChange }: { labels: string[]; selection: number[]; onChange: (value: number[]) => void }) {
  return (
    <div className="plot-tools">
      {labels.map((label, index) => (
        <Label key={label} className="check-field">
          <Checkbox checked={selection.includes(index)} onCheckedChange={(enabled) => onChange(
            enabled ? [...selection, index].sort() : selection.filter((item) => item !== index),
          )} />{label}
        </Label>
      ))}
    </div>
  )
}

function Plot({ label, empty, samples, series }: { label: string; empty: string; samples: SignalSample[]; series: Series[] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const available = series.some(({ values }) => values.some(Number.isFinite))
  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const observer = new ResizeObserver(() => paint(canvas, samples, series))
    const theme = window.matchMedia("(prefers-color-scheme: dark)")
    const redraw = () => paint(canvas, samples, series)
    observer.observe(canvas)
    theme.addEventListener("change", redraw)
    redraw()
    return () => {
      observer.disconnect()
      theme.removeEventListener("change", redraw)
    }
  }, [samples, series])
  return <div className="chart"><canvas ref={ref} role="img" aria-label={label} />{!available && <p>{empty}</p>}</div>
}

function Logs({ telemetry }: { telemetry: Telemetry | null }) {
  const [source, setSource] = useState<"diagnostics" | "workflow">("diagnostics")
  const [threshold, setThreshold] = useState(10)
  const logs = telemetry?.logs.filter(({ level }) => level >= threshold).reverse() ?? []
  return (
    <div className="workspace-column">
      <section className="workspace-section" aria-label="Raw data">
        <header className="section-heading">
          <h2>Raw data</h2>
          <NativeSelect size="sm" aria-label="Source" value={source} onChange={(event) => setSource(event.currentTarget.value === "workflow" ? "workflow" : "diagnostics")}>
            <NativeSelectOption value="diagnostics">Diagnostics</NativeSelectOption>
            <NativeSelectOption value="workflow">Operation status</NativeSelectOption>
          </NativeSelect>
        </header>
        <pre className="log-view">{telemetry && JSON.stringify(telemetry[source], null, 2)}</pre>
      </section>
      <section className="workspace-section" aria-label="ROS logs">
        <header className="section-heading">
          <h2>ROS logs</h2>
          <NativeSelect size="sm" aria-label="Log level" value={threshold} onChange={(event) => setThreshold(Number(event.currentTarget.value))}>
            <NativeSelectOption value={10}>All levels</NativeSelectOption>
            <NativeSelectOption value={20}>Info and above</NativeSelectOption>
            <NativeSelectOption value={30}>Warning and above</NativeSelectOption>
            <NativeSelectOption value={40}>Error and above</NativeSelectOption>
          </NativeSelect>
        </header>
        <div className="log-list">
          {logs.length ? logs.map((item, index) => (
            <div className="log-line" key={`${item.seconds}:${index}`}>
              <strong>{new Date(item.seconds * 1000).toLocaleTimeString("en-GB")} {item.name}</strong>
              <p>{item.message}</p>
            </div>
          )) : <p className="inline-empty">No logs at this level</p>}
        </div>
      </section>
    </div>
  )
}
