import { useState, type FormEvent } from "react"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { FormMessage } from "@/components/feedback"
import { json, useCommand } from "@/lib/api"

export function Login() {
  const incorrect = new URLSearchParams(window.location.search).get("invalid") === "1"
  return (
    <main className="login-page">
      <section className="login-form">
        <h1>A1 遥操</h1>
        <form action="/login" method="post" className="field-form" autoComplete="off">
          <label className="field">密码<Input name="password" type="password" autoComplete="off" required /></label>
          {incorrect && <p className="form-message" data-error="true" role="alert">密码不正确。</p>}
          <Label className="check-field cursor-pointer">
            <Checkbox name="remember" value="1" />
            记住此浏览器
          </Label>
          <Button type="submit">登录</Button>
        </form>
      </section>
    </main>
  )
}

export function PasswordSettings() {
  const command = useCommand()
  const [open, setOpen] = useState(false)
  function changeOpen(next: boolean) {
    if (command.pending && !next) return
    command.setMessage(undefined)
    setOpen(next)
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const values = Object.fromEntries(new FormData(form))
    void command.run(async () => {
      await json("/api/password", { values })
      form.reset()
      command.setMessage({ text: "密码已修改。" })
    })
  }
  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      <DialogTrigger asChild><Button variant="ghost" size="sm">密码</Button></DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>修改密码</DialogTitle>
          <DialogDescription>修改密码后，其他会话会退出。</DialogDescription>
        </DialogHeader>
        <form className="field-form" autoComplete="off" onSubmit={submit}>
          <label className="field">当前密码<Input name="current" type="password" autoComplete="off" required /></label>
          <label className="field">新密码<Input name="new" type="password" autoComplete="off" required /></label>
          <FormMessage message={command.message} />
          <DialogFooter>
            <Button type="button" variant="ghost" disabled={command.pending} onClick={() => changeOpen(false)}>关闭</Button>
            <Button type="submit" disabled={command.pending}>保存密码</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
