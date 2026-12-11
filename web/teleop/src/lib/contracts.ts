export type InputAction = { id: string; label: string; tone: string }
export type Progress = {
  id: string
  label: string
  current: number | null
  total: number | null
  phase: string
  detail: string
}

export type Workflow = {
  active: boolean
  state: string
  workflow: string
  name: string
  run_id: string
  revision: number
  input_revision: number
  input_phase: string
  input_detail: string
  status_line: string
  input_actions: InputAction[]
  progress: Progress[]
}
export type WorkflowStatus = Workflow & { logs: string[]; control_enabled: boolean; exit_code: number | null }
export type CollectionStatus = (Workflow & { available: true }) | { available: false; error: string }

export type CameraName = "front" | "wrist"
export type Diagnostic = { name: string; level: number; message: string; values: Record<string, string> }
export type Transform = { parent: string; child: string; static: boolean; position: number[]; quaternion: number[] }
export type RosLog = { seconds: number; level: number; name: string; message: string }
export type ArmPresence = Record<"leader" | "follower", boolean | null>
export type Telemetry = {
  cameras: Record<CameraName, boolean>
  devices: Record<CameraName | "leader" | "follower", boolean | null>
  workflow: CollectionStatus
  control_enabled: boolean
  robot_live: boolean
  leader_positions: Record<string, number> | null
  diagnostics: Diagnostic[]
  transforms: Transform[]
  logs: RosLog[]
}

export type SignalSources = (number[] | null)[]
export type SignalSample = [sequence: number, time: number, joints: SignalSources, gripper: SignalSources]
export type SignalWindow = {
  joints: string[]
  latest: number
  oldest: number
  samples: SignalSample[]
}

export type FieldValue = string | boolean
export type FormValues = Record<string, FieldValue>
export type Option = { value: string; label?: string; depends_value?: string }
export type WorkflowField = {
  name: string
  label: string
  type: "select" | "checkbox" | "text" | "combobox"
  required?: boolean
  placeholder?: string
  options?: Option[]
  depends_on?: string
  default?: FieldValue | null
}
export type WorkflowForm = {
  id: string
  label: string
  submit_label: string
  title?: string
  confirm?: string
  fields: WorkflowField[]
}
export type Catalog = {
  workflows: WorkflowForm[]
  camera_controls: { label: string; workflow: string; values: FormValues; confirm?: string }[]
}

export const inputGate = (workflow: Workflow) => `${workflow.run_id}:${workflow.input_revision}`
