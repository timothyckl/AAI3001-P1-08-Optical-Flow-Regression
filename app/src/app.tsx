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
        <h1>Optical Flow Regression</h1>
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
                {Object.entries(models).map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
              </SelectContent>
            </Select>
          </div>
          {demo.running ? (
            <Button type="button" size="lg" variant="outline" disabled={demo.phase !== "running"} onClick={demo.stop}>
              <Square aria-hidden="true" /> Stop
            </Button>
          ) : (
            <Button type="button" size="lg" disabled={demo.busy || !video} onClick={demo.start}>
              <Play aria-hidden="true" fill="currentColor" />
              {demo.phase === "complete" || demo.phase === "stopped" ? "Run again" : "Run"}
            </Button>
          )}
        </CardContent>
      </Card>

      <div className="run-details">
        <div className="file-details">
          <span><Video aria-hidden="true" />{video?.name ?? "Video · 20 fps or higher · up to 500 MB"}</span>
          {video && <span className="metadata">{video.width} × {video.height} · {Number(video.fps.toFixed(2))} fps</span>}
          {video && (
            <span className="label-details" title={demo.labels}>
              <FileText aria-hidden="true" />
              {demo.labels ?? "Optional .txt labels in m/s"}
            </span>
          )}
        </div>
        <div className="run-status">
          <Badge variant="outline" data-phase={demo.loadingLabels ? undefined : demo.phase} role="status">
            {demo.loadingLabels ? "Checking labels" : phaseLabels[demo.phase]}
          </Badge>
          {demo.running && <span>{Math.floor(demo.progress * 100)}%</span>}
        </div>
      </div>
      {demo.running && <Progress className="run-progress" value={demo.progress * 100} aria-label="Inference progress" />}
      {demo.error && <p className="error-message" role="alert">{demo.error}</p>}

      <div className="preview-grid">
        <Card className="preview-card">
          <CardHeader className="preview-header">
            <CardTitle><h2>Current frame</h2></CardTitle>
          </CardHeader>
          <CardContent className="media-content">
            <MediaPreview source={preview?.frame ?? video?.frame} alt="Cropped dashcam frame">
              <Film aria-hidden="true" /> Upload a video to preview its first frame.
            </MediaPreview>
          </CardContent>
        </Card>
        <Card className="preview-card">
          <CardHeader className="preview-header">
            <CardTitle><h2>Optical flow</h2></CardTitle>
          </CardHeader>
          <CardContent className="media-content flow-content">
            <MediaPreview source={preview?.flow} alt="Optical flow for the current frame pair">
              <Activity aria-hidden="true" /> Motion appears when the model runs.
            </MediaPreview>
            <div className="flow-legend">
              <img src={apiUrl("/flow-legend")} alt="" width={33} height={33} />
              <span>Colour shows direction. Brightness shows magnitude.</span>
            </div>
          </CardContent>
        </Card>
      </div>

      <Card className="analysis-card">
        <CardHeader className="analysis-header">
          <div className="speed-metrics">
            <div className="speed-metric">
              <CardTitle><h2>Predicted speed</h2></CardTitle>
              <SpeedValue value={speed} />
            </div>
            <div className="speed-metric error-metric">
              <h3>Absolute error</h3>
              <SpeedValue value={error} />
            </div>
          </div>
          <label className="truth-control">
            Show true speed
            <Switch size="sm" checked={demo.showTruth} disabled={!demo.labels} onCheckedChange={demo.setShowTruth} />
          </label>
        </CardHeader>
        <CardContent>
          <Suspense fallback={<div className="speed-chart" />}>
            <SpeedChart points={points} activePoint={activePoint} duration={video?.duration} showTruth={demo.showTruth} />
          </Suspense>
          <ReviewTimeline
            key={`${video?.id}-${demo.model}-${demo.running}`}
            points={points}
            selected={demo.activeIndex}
            disabled={demo.busy}
            onSeek={demo.seek}
          />
        </CardContent>
      </Card>
    </main>
  )
}
