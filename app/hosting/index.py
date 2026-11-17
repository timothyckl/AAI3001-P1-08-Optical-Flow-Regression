"""ASGI entrypoint for the Vercel Python Function."""

from urllib.parse import parse_qs, urlencode

from app.server import app as dashboard


async def app(scope, receive, send):
    if scope["type"] == "http":
        query = parse_qs(scope["query_string"].decode("ascii"))
        path = query.pop("route", ["/api/health"])[0]
        # The browser uses a single Function endpoint for all FastAPI routes.
        scope = {**scope, "path": path, "query_string": urlencode(query, doseq=True).encode("ascii")}
    await dashboard(scope, receive, send)
