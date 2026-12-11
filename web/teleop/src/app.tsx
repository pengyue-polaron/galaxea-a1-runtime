import { lazy, Suspense, useState } from "react"
import { Status, useConfirm, WorkspaceLoading } from "@/components/feedback"
import { Overview } from "@/components/overview"
import { PasswordSettings } from "@/components/account"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { usePoll } from "@/lib/api"
import { useCatalog } from "@/lib/catalog"
import type { Telemetry } from "@/lib/contracts"

const Signals = lazy(() => import("@/components/signals"))
const Inference = lazy(() => import("@/components/inference"))
const LeaderJoints = lazy(() => import("@/components/leader-joints"))
const Operations = lazy(() => import("@/components/operations").then(({ Operations }) => ({ default: Operations })))

export default function Workspace() {
  const { value: telemetry, error } = usePoll<Telemetry>("/api/state", 500)
  const registry = useCatalog(true)
  const { confirm, dialog } = useConfirm()
  const [tab, setTab] = useState("overview")
  const [visited, setVisited] = useState(new Set(["overview"]))
  function navigate(next: string) {
    setTab(next)
    setVisited((current) => current.has(next) ? current : new Set([...current, next]))
  }

  return (
    <Tabs className="workspace" value={tab} onValueChange={navigate}>
      <header className="topbar">
        <div className="topbar-inner">
          <span className="brand">A1 Teleop</span>
          <TabsList className="primary-tabs" variant="line" aria-label="Workspace">
            <TabsTrigger value="overview">Collection</TabsTrigger>
            <TabsTrigger value="leader">Leader joints</TabsTrigger>
            <TabsTrigger value="inference">Inference</TabsTrigger>
            <TabsTrigger value="operations">Operations</TabsTrigger>
            <TabsTrigger value="signals">Signals &amp; logs</TabsTrigger>
          </TabsList>
          <div className="account">
            <Status tone={telemetry ? "ok" : error ? "error" : "neutral"} role="status">
              {telemetry ? "Connected" : error ? "Disconnected" : "Connecting"}
            </Status>
            <PasswordSettings />
            <form action="/logout" method="post"><Button variant="ghost" size="sm" type="submit">Sign out</Button></form>
          </div>
        </div>
      </header>
      <main className="workspace-main">
        <TabsContent value="overview" forceMount><Overview telemetry={telemetry} active={tab === "overview"} registry={registry}
          confirm={confirm} openOperations={() => navigate("operations")} /></TabsContent>
        <Suspense fallback={<WorkspaceLoading pane />}>
          <TabsContent value="leader"><LeaderJoints telemetry={telemetry} /></TabsContent>
          {visited.has("signals") && <TabsContent value="signals" forceMount>
            <Signals telemetry={telemetry} active={tab === "signals"} />
          </TabsContent>}
          {visited.has("inference") && <TabsContent value="inference" forceMount>
            <Inference active={tab === "inference"} telemetry={telemetry} confirm={confirm} registry={registry} />
          </TabsContent>}
          {visited.has("operations") && <TabsContent value="operations" forceMount>
            <Operations active={tab === "operations"} confirm={confirm} registry={registry} />
          </TabsContent>}
        </Suspense>
      </main>
      {dialog}
    </Tabs>
  )
}
