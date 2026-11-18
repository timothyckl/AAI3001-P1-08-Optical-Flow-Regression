import { createHmac } from "node:crypto"
import { head, issueSignedToken, presignUrl } from "@vercel/blob"
import { handleUploadPresigned } from "@vercel/blob/client"

const kinds = {
  video: { limit: 500 * 1024 ** 2, types: ["video/*", "application/octet-stream"] },
  labels: { limit: 20 * 1024 ** 2, types: ["text/plain", "application/octet-stream"] },
}

function validatePath(pathname) {
  const match = /^(video|labels)\/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\.[a-z0-9]{1,10}$/.exec(pathname)
  if (!match) throw new Error("Invalid upload path.")
  return [match[1], match[2]]
}

export default async function handler(request, response) {
  response.setHeader("Cache-Control", "no-store")
  if (request.method !== "POST") return response.status(405).json({ detail: "Use POST." })

  try {
    const body = request.body
    if (body.type === "read") {
      const [kind, id] = validatePath(body.pathname)
      const key = process.env.DATABASE_URL || process.env.POSTGRES_URL
      if (!key) return response.status(503).json({ detail: "The database is not connected." })
      const item = await head(body.pathname)
      if (!item.size || item.size > kinds[kind].limit) throw new Error("Invalid file size.")
      const validUntil = Date.now() + 24 * 60 * 60 * 1000
      const token = await issueSignedToken({ pathname: body.pathname, operations: ["get"], validUntil })
      const { presignedUrl } = await presignUrl(token, { pathname: body.pathname, operation: "get", validUntil })
      // The signature covers the object path. Use the actual private host from Blob metadata.
      const endpoint = new URL(item.url)
      endpoint.search = new URL(presignedUrl).search
      const url = endpoint.toString()
      const signature = createHmac("sha256", key).update([kind, id, url].join("\n")).digest("hex")
      return response.json({ id, url, signature })
    }

    const result = await handleUploadPresigned({
      body, request,
      async getSignedToken(pathname) {
        const [kind] = validatePath(pathname)
        const { limit, types } = kinds[kind]
        const validUntil = Date.now() + 15 * 60 * 1000
        return {
          token: await issueSignedToken({
            pathname, operations: ["put"], maximumSizeInBytes: limit,
            allowedContentTypes: types, validUntil,
          }),
          urlOptions: { addRandomSuffix: false, allowOverwrite: false, ttlDays: 1 },
        }
      },
    })
    return response.json(result)
  } catch (error) {
    console.error(error.name)
    return response.status(400).json({ detail: "The private upload could not be authorised." })
  }
}
