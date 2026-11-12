import { lazy, Suspense, useRef } from "react"
import type { ReactNode } from "react"
import { Activity, FileText, Film, Play, Square, Upload, Video } from "lucide-react"

import { ReviewTimeline } from "@/components/review-timeline"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { apiUrl, models, type Model } from "@/lib/api"
import { useSpeedDemo } from "@/lib/use-speed-demo"

const SpeedChart = lazy(() => import("@/components/speed-chart"))

function FileButton({ accept, disabled, onFile, children }: {
  accept: string
  disabled: boolean
  onFile: (file: File) => void
  children: ReactNode
}) {
  const input = useRef<HTMLInputElement>(null)
  return (
    <>
      <Button type="button" variant="outline" size="lg" disabled={disabled} onClick={() => input.current?.click()}>
        {children}
      </Button>
      <input
        ref={input}
        type="file"
        accept={accept}
        hidden
        onChange={(event) => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ""
          if (file) onFile(file)
        }}
      />
    </>
  )
}

function MediaPreview({ source, alt, children }: { source?: string; alt: string; children: ReactNode }) {
  return (
    <div className="media-preview">
      {source ? <img src={source} alt={alt} /> : <div className="media-empty">{children}</div>}
    </div>
  )
}

function SpeedValue({ value }: { value?: number }) {
  return (
    <div className="speed-value">
      <span className="speed-primary">{value?.toFixed(2) ?? "—"} m/s</span>
      <span className="speed-secondary">{value === undefined ? "—" : (value * 3.6).toFixed(2)} km/h</span>
    </div>
  )
}

const phaseLabels = {
  idle: "Awaiting video",
  checking: "Checking video",
  ready: "Ready",
  starting: "Preparing",
  running: "Processing",
  stopping: "Stopping",
  complete: "Complete",
  stopped: "Stopped",
}

export function App() {
  const demo = useSpeedDemo()
  const { video, preview, points, activePoint } = demo
  const speed = activePoint?.speed
  const error = activePoint && activePoint.truth !== null ? Math.abs(activePoint.speed - activePoint.truth) : undefined

  return (
    <main className="dashboard">
      <header className="page-heading">
        <h1>Vehicle Speed Demo</h1>
        <p>Estimate vehicle speed from dashcam footage.</p>
      </header>

      <Card className="toolbar">
        <CardContent className="toolbar-content">
          <div className="upload-actions">
            <FileButton accept="video/*,.hevc,.h265,.mkv" disabled={demo.busy} onFile={demo.chooseVideo}>
              <Upload aria-hidden="true" /> Upload video
            </FileButton>
            <FileButton accept=".txt,text/plain" disabled={demo.busy || !video} onFile={demo.chooseLabels}>
              <FileText aria-hidden="true" /> Upload labels
            </FileButton>
          </div>
          <div className="model-field">
            <label htmlFor="model">Model</label>
            <Select value={demo.model} onValueChange={(model) => demo.chooseModel(model as Model)} disabled={demo.busy}>
              <SelectTrigger id="model" className="model-trigger"><SelectValue /></SelectTrigger>
              <SelectContent>
