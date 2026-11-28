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

const jointLabels = ["实测", "待执行", "已转发"]
const gripperLabels = ["实测", "目标", "已转发"]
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
        <section className="workspace-section" aria-label="关节位置">
          <header className="section-heading">
            <h2>关节位置 <span className="unit">rad</span></h2>
            <NativeSelect size="sm" aria-label="关节" value={selectedJoint} onChange={(event) => setJoint(event.currentTarget.value)}>
              <NativeSelectOption value="all">全部关节</NativeSelectOption>
              {joints.map((name) => <NativeSelectOption key={name} value={name}>{name}</NativeSelectOption>)}
            </NativeSelect>
          </header>
          <div className="section-body">
            <SeriesControls labels={jointLabels} selection={jointSelection} onChange={setJointSelection} />
            <div className="joint-legend" aria-label="关节颜色">
              {joints.map((name, index) => <StatusTrace key={name} color={signalColor(index)} name={name} />)}
            </div>
            <Plot label="关节位置时序图" empty="等待关节反馈" samples={samples} series={jointSeries} />
          </div>
        </section>
        <section className="workspace-section" aria-label="夹爪行程">
          <header className="section-heading"><h2>夹爪行程 <span className="unit">mm</span></h2></header>
          <div className="section-body">
            <SeriesControls labels={gripperLabels} selection={gripperSelection} onChange={setGripperSelection} />
            <Plot label="夹爪行程时序图" empty="等待夹爪反馈" samples={samples} series={gripperSeries} />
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
      <section className="workspace-section" aria-label="原始数据">
        <header className="section-heading">
          <h2>原始数据</h2>
          <NativeSelect size="sm" aria-label="来源" value={source} onChange={(event) => setSource(event.currentTarget.value === "workflow" ? "workflow" : "diagnostics")}>
            <NativeSelectOption value="diagnostics">诊断</NativeSelectOption>
            <NativeSelectOption value="workflow">运行状态</NativeSelectOption>
          </NativeSelect>
        </header>
        <pre className="log-view">{telemetry && JSON.stringify(telemetry[source], null, 2)}</pre>
      </section>
      <section className="workspace-section" aria-label="ROS 日志">
        <header className="section-heading">
          <h2>ROS 日志</h2>
          <NativeSelect size="sm" aria-label="日志级别" value={threshold} onChange={(event) => setThreshold(Number(event.currentTarget.value))}>
            <NativeSelectOption value={10}>全部级别</NativeSelectOption>
            <NativeSelectOption value={20}>信息及以上</NativeSelectOption>
            <NativeSelectOption value={30}>警告及以上</NativeSelectOption>
            <NativeSelectOption value={40}>错误及以上</NativeSelectOption>
          </NativeSelect>
        </header>
        <div className="log-list">
          {logs.length ? logs.map((item, index) => (
            <div className="log-line" key={`${item.seconds}:${index}`}>
              <strong>{new Date(item.seconds * 1000).toLocaleTimeString()} {item.name}</strong>
              <p>{item.message}</p>
            </div>
          )) : <p className="inline-empty">该级别暂无日志</p>}
        </div>
      </section>
    </div>
  )
}
