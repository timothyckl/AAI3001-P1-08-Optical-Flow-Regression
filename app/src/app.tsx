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
