import { lazy, Suspense } from "react"
import { createRoot } from "react-dom/client"
import { Login } from "@/components/account"
import { WorkspaceLoading } from "@/components/feedback"
import "./theme.css"

const Workspace = lazy(() => import("./app"))
const login = window.location.pathname === "/login"
if (login) document.title = "Sign in · Galaxea A1"

createRoot(document.getElementById("root")!).render(
  login ? <Login /> : <Suspense fallback={<WorkspaceLoading />}><Workspace /></Suspense>,
)
