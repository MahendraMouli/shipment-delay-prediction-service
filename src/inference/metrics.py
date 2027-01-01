"""Prometheus metrics and ASGI request instrumentation.

Metrics are process-local. Run one Uvicorn worker per container/pod and let
Prometheus scrape each replica separately. If multiple workers are introduced
inside one container, configure prometheus_client multiprocess mode explicitly.
"""

from time import perf_counter

from prometheus_client import Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send


HTTP_METHODS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)

HTTP_REQUESTS = Counter(
    "shipment_api_http_requests",
    "Total HTTP requests handled by the shipment inference API.",
    labelnames=("method", "route", "status_code"),
)

HTTP_ERRORS = Counter(
    "shipment_api_http_errors",
    "Total HTTP responses with 4xx or 5xx status codes.",
    labelnames=("method", "route", "status_code"),
)

HTTP_REQUEST_DURATION = Histogram(
    "shipment_api_http_request_duration_seconds",
    "End-to-end time spent handling an HTTP request, in seconds.",
    labelnames=("method", "route"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)


class PrometheusHTTPMiddleware:
    """Record bounded HTTP request metrics using route templates, not raw paths."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return

        raw_method = str(scope.get("method", "OTHER")).upper()
        method = raw_method if raw_method in HTTP_METHODS else "OTHER"

        started_at = perf_counter()
        status_code = 500

        async def send_with_status(message: Message) -> None:
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = int(message["status"])

            await send(message)

        try:
            await self.app(scope, receive, send_with_status)
        finally:
            # Starlette adds the matched route to the ASGI scope. Using the
            # route template prevents IDs and arbitrary URL paths becoming
            # unbounded Prometheus label values.
            route = scope.get("route")
            route_template = getattr(route, "path", None) or "unmatched"
            status_label = str(status_code)

            HTTP_REQUESTS.labels(
                method=method,
                route=route_template,
                status_code=status_label,
            ).inc()

            if status_code >= 400:
                HTTP_ERRORS.labels(
                    method=method,
                    route=route_template,
                    status_code=status_label,
                ).inc()

            HTTP_REQUEST_DURATION.labels(
                method=method,
                route=route_template,
            ).observe(perf_counter() - started_at)
