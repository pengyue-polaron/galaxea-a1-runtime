import { useRef, useState, type ComponentProps } from "react"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "@/components/ui/alert-dialog"

export type Tone = "neutral" | "ok" | "warning" | "error"

export function Status({ tone = "neutral", ...props }: ComponentProps<"span"> & { tone?: Tone }) {
  return <span className="status" data-tone={tone} {...props} />
}

export function FormMessage({ message }: { message?: { text: string; error?: boolean } }) {
  return message && <p className="form-message" data-error={message.error} role="status">{message.text}</p>
}

type Confirmation = { title: string; description: string; action?: string }
export type Confirm = (prompt: Confirmation) => Promise<boolean>

export function useConfirm() {
  const [prompt, setPrompt] = useState<Confirmation>()
  const response = useRef<((choice: boolean) => void) | null>(null)
  const focusOrigin = useRef<HTMLElement | null>(null)
  const confirm: Confirm = (next) => {
    if (response.current) return Promise.resolve(false)
    focusOrigin.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
    setPrompt(next)
    return new Promise((resolve) => { response.current = resolve })
  }
  function finish(choice: boolean) {
    response.current?.(choice)
    response.current = null
    setPrompt(undefined)
  }

  const dialog = (
    <AlertDialog open={!!prompt} onOpenChange={(open) => { if (!open) finish(false) }}>
      <AlertDialogContent onCloseAutoFocus={(event) => { event.preventDefault(); focusOrigin.current?.focus() }}>
        <AlertDialogHeader>
          <AlertDialogTitle>{prompt?.title}</AlertDialogTitle>
          <AlertDialogDescription>{prompt?.description}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={() => finish(true)}>{prompt?.action || "Confirm"}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
  return { confirm, dialog }
}
