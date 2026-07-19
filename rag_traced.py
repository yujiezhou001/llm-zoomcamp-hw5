from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import ProxyTracerProvider

from rag_helper import RAGBase
from sqlite_exporter import SQLiteSpanExporter

db_path = "/workspaces/llm-zoomcamp-hw5/traces.db"

def _configure_tracing():
    provider = trace.get_tracer_provider()
    if isinstance(provider, ProxyTracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)

    if not getattr(provider, "_rag_console_exporter_added", False):
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        provider._rag_console_exporter_added = True

    if not getattr(provider, "_rag_sqlite_exporter_added", False):
        provider.add_span_processor(SimpleSpanProcessor(SQLiteSpanExporter(db_path)))
        provider._rag_sqlite_exporter_added = True


_configure_tracing()
tracer = trace.get_tracer("llm-zoomcamp")

class RAGTraced(RAGBase):
    """RAGBase with each core method wrapped in its own OpenTelemetry span."""

    def search(self, query, num_results=5):
        with tracer.start_as_current_span("search") as span:
            results = super().search(query, num_results=num_results)
            return results

    def llm(self, prompt):
        with tracer.start_as_current_span("llm") as span:
            response = super().llm(prompt)
            usage = getattr(response, "usage", None)
            span.set_attribute("model", getattr(response, "model", self.model))
            span.set_attribute("input_tokens", getattr(usage, "input_tokens", 0))
            span.set_attribute("output_tokens", getattr(usage, "output_tokens", 0))
            return response

    def rag(self, query):
        with tracer.start_as_current_span("rag") as span:
            answer = super().rag(query)
            trace.get_tracer_provider().force_flush()
            return answer