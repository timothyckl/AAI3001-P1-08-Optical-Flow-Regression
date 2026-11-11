import { useRef, useState } from "react"

import {
  reviewPair, runVideo, stopRun, uploadLabels, uploadVideo,
  type Model, type Point, type Preview, type Video,
} from "./api"

type Phase = "idle" | "checking" | "ready" | "starting" | "running" | "stopping" | "complete" | "stopped"

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Try again."
}

export function useSpeedDemo() {
  const [video, setVideo] = useState<Video>()
  const [model, setModel] = useState<Model>("gru")
  const [phase, setPhase] = useState<Phase>("idle")
  const [labels, setLabels] = useState<string>()
  const [loadingLabels, setLoadingLabels] = useState(false)
  const [showTruth, setShowTruth] = useState(false)
  const [points, setPoints] = useState<Point[]>([])
  const [preview, setPreview] = useState<Preview>()
  const [selected, setSelected] = useState<number>()
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string>()
  const review = useRef<AbortController | null>(null)

  const running = phase === "starting" || phase === "running" || phase === "stopping"
  const busy = running || phase === "checking" || loadingLabels
  const activeIndex = selected ?? points.length - 1

  function clearRun() {
    review.current?.abort()
    setPreview(undefined)
    setPoints([])
    setSelected(undefined)
    setProgress(0)
    setError(undefined)
  }

  async function chooseVideo(file: File) {
    clearRun()
    setVideo(undefined)
    setLabels(undefined)
    setShowTruth(false)
    setPhase("checking")
    try {
      setVideo(await uploadVideo(file))
      setPhase("ready")
    } catch (error) {
      setError(errorMessage(error))
      setPhase("idle")
    }
  }

  async function chooseLabels(file: File) {
    if (!video) return
    setLoadingLabels(true)
    setError(undefined)
    try {
      const updated = await uploadLabels(video, file)
      setLabels(file.name)
      setShowTruth(true)
      setPoints((current) => current.length ? updated.points : current)
    } catch (error) {
      setError(errorMessage(error))
    } finally {
      setLoadingLabels(false)
    }
  }

  function chooseModel(value: Model) {
    if (value === model) return
    clearRun()
    setModel(value)
    setPhase(video ? "ready" : "idle")
  }

  async function start() {
    if (!video) return
    clearRun()
    setPhase("starting")
    try {
      const result = await runVideo(video, model, () => setPhase("running"), (snapshot) => {
        setPreview({ frame: snapshot.frame, flow: snapshot.flow })
        setPoints((current) => [...current, ...snapshot.points])
        setProgress(snapshot.progress)
      })
      setPhase(result)
    } catch (error) {
      setError(errorMessage(error))
      setPhase("stopped")
    }
  }

  async function stop() {
    if (!video) return
    setPhase("stopping")
    try {
      await stopRun(video)
    } catch (error) {
      setError(errorMessage(error))
      setPhase((current) => current === "stopping" ? "running" : current)
    }
  }

  async function seek(index: number) {
    if (!video || busy || !points[index]) return
    review.current?.abort()
    const controller = new AbortController()
    review.current = controller
    setError(undefined)
    try {
      const frame = await reviewPair(video, index, controller.signal)
      if (!controller.signal.aborted) {
        setPreview(frame)
        setSelected(index)
      }
    } catch (error) {
      if (!controller.signal.aborted) setError(errorMessage(error))
    }
  }

  return {
    video, model, phase, labels, showTruth, points, preview, progress, error,
    running, busy, loadingLabels, activeIndex, activePoint: points[activeIndex],
    chooseVideo, chooseLabels, chooseModel, setShowTruth, start, stop, seek,
  }
}
