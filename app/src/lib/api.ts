export const models = {
  cnn: "CNN",
  gru: "CNN-GRU",
  transformer: "CNN-Transformer",
} as const

export type Model = keyof typeof models

export type Video = {
  id: string
  name: string
  fps: number
  duration: number
  width: number
  height: number
  frame: string
}

export type Point = {
  time: number
  speed: number
  truth: number | null
}

export type Preview = {
  frame: string
  flow: string
}

type Snapshot = Preview & {
  type: "snapshot"
  points: Point[]
  progress: number
}

type RunEvent =
  | Snapshot
  | { type: "complete" | "stopped" }
  | { type: "error"; message: string }

const hosted = import.meta.env.VITE_VERCEL_UPLOADS === "1"

export function apiUrl(path: string) {
  if (!hosted) return `/api${path}`
  const url = new URL(`/api${path}`, window.location.origin)
  url.searchParams.set("route", url.pathname)
  return `/api/dashcam${url.search}`
}

async function privateUpload(file: File, kind: "video" | "labels"): Promise<RequestInit> {
  const { uploadPresigned } = await import("@vercel/blob/client")
  const extension = file.name.toLowerCase().match(/\.([a-z0-9]{1,10})$/)?.[1]
  const pathname = `${kind}/${crypto.randomUUID()}.${extension ?? (kind === "video" ? "mp4" : "txt")}`
  await uploadPresigned(pathname, file, {
    access: "private",
    handleUploadUrl: "/api/blob",
    multipart: file.size > 100 * 1024 ** 2,
    contentType: file.type || (kind === "labels" ? "text/plain" : "application/octet-stream"),
  })
  const headers = { "Content-Type": "application/json" }
  const receipt = await fetch("/api/blob", {
    method: "POST", headers, body: JSON.stringify({ type: "read", pathname }),
  })
  await ensureSuccess(receipt)
  return { headers, body: JSON.stringify(await receipt.json()) }
}

async function ensureSuccess(response: Response) {
  if (response.ok) return
  const body = await response.json().catch(() => null)
  throw new Error(typeof body?.detail === "string" ? body.detail : "The request failed. Try again.")
}

async function request(path: string, options?: RequestInit) {
  const response = await fetch(apiUrl(path), options)
  await ensureSuccess(response)
  return response
}

export async function uploadVideo(file: File): Promise<Video> {
  const query = new URLSearchParams({ name: file.name })
  const upload = hosted ? await privateUpload(file, "video") : { body: file }
  return (await request(`/videos?${query}`, { method: "POST", ...upload })).json()
}

export async function uploadLabels(video: Video, file: File): Promise<{ points: Point[] }> {
  const upload = hosted ? await privateUpload(file, "labels") : { body: file }
  return (await request(`/videos/${video.id}/labels`, { method: "PUT", ...upload })).json()
}

export async function stopRun(video: Video) {
  await request(`/videos/${video.id}/stop`, { method: "POST" })
}

export async function reviewPair(video: Video, index: number, signal: AbortSignal): Promise<Preview> {
  return (await request(`/videos/${video.id}/review/${index}`, { signal })).json()
}

export async function runVideo(
  video: Video, model: Model, onReady: () => void, onSnapshot: (snapshot: Snapshot) => void,
) {
  const response = await request(`/videos/${video.id}/run?model=${model}`, { method: "POST" })
  if (!response.body) throw new Error("The server did not return a prediction stream.")
  onReady()

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffered = ""
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) throw new Error("The prediction stream ended early. Try running again.")
      buffered += value
      const lines = buffered.split("\n")
      buffered = lines.pop() ?? ""
      for (const line of lines) {
        if (!line) continue
        const event: RunEvent = JSON.parse(line)
        if (event.type === "error") throw new Error(event.message)
        if (event.type === "snapshot") onSnapshot(event)
        else return event.type
      }
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
