import { lazy, Suspense } from "react"
import { createRoot } from "react-dom/client"
import { Login } from "@/components/account"
import "./theme.css"

const Workspace = lazy(() => import("./app"))
const login = window.location.pathname === "/login"
if (login) document.title = "登录 · Galaxea A1"

createRoot(document.getElementById("root")!).render(
  login ? <Login /> : <Suspense fallback={<p className="inline-empty" role="status">工作台加载中…</p>}><Workspace /></Suspense>,
)
