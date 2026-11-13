import { useRef, useState } from "react"
import { SkipBack, SkipForward } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import type { Point } from "@/lib/api"

const SEEK_SECONDS = 10

function nearestPoint(points: Point[], time: number) {
  let first = 0
  let last = points.length - 1
  while (first < last) {
    const middle = Math.floor((first + last) / 2)
    if (points[middle].time < time) first = middle + 1
    else last = middle
  }
  return first > 0 && time - points[first - 1].time <= points[first].time - time
    ? first - 1 : first
}

type ReviewTimelineProps = {
  points: Point[]
  selected: number
  disabled: boolean
  onSeek: (index: number) => Promise<void>
}

export function ReviewTimeline({ points, selected, disabled, onSeek }: ReviewTimelineProps) {
  const [draft, setDraft] = useState<number>()
  const pendingSeek = useRef(0)
  const index = draft ?? Math.max(0, selected)
  const time = points[index]?.time ?? 0
  const timeLabel = `${time.toFixed(2)} s`
  const last = points.length - 1
  const locked = disabled || points.length < 2

  async function seek(next: number) {
    const request = ++pendingSeek.current
    setDraft(next)
    try {
      await onSeek(next)
    } finally {
      if (pendingSeek.current === request) {
        setDraft((current) => current === next ? undefined : current)
      }
    }
  }

  return (
    <div className="review-timeline">
      <span className="review-label">Review time (s)</span>
      <div className="review-actions" role="group" aria-label="Review controls">
        <Button type="button" variant="outline" size="icon-sm" aria-label="Go to start" title="Go to start"
          disabled={locked || index === 0} onClick={() => void seek(0)}>
          <SkipBack aria-hidden="true" />
        </Button>
        <Button type="button" variant="outline" size="sm" aria-label="Back 10 seconds"
          disabled={locked || index === 0} onClick={() => void seek(nearestPoint(points, time - SEEK_SECONDS))}>
          −10 s
        </Button>
        <Button type="button" variant="outline" size="sm" aria-label="Forward 10 seconds"
          disabled={locked || index >= last} onClick={() => void seek(nearestPoint(points, time + SEEK_SECONDS))}>
          +10 s
        </Button>
        <Button type="button" variant="outline" size="icon-sm" aria-label="Go to end" title="Go to end"
          disabled={locked || index >= last} onClick={() => void seek(last)}>
          <SkipForward aria-hidden="true" />
        </Button>
      </div>
      <Slider
        aria-label="Review time"
        aria-valuetext={timeLabel}
        min={0}
        max={Math.max(1, last)}
        step={1}
        value={[index]}
        disabled={locked}
        onValueChange={([value]) => setDraft(value)}
        onValueCommit={([value]) => void seek(value)}
      />
      <span className="time-value">{timeLabel}</span>
    </div>
  )
}
