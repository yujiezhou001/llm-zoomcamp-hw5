from opentelemetry import trace

tracer = trace.get_tracer("llm-zoomcamp")

from rag_helper import RAGBase

class RAGTraced(RAGBase):
    """RAGBase with each core method wrapped in its own OpenTelemetry span."""

    def search(self, query, num_results=5):
        with tracer.start_as_current_span("search") as span:
            results = super().search(query, num_results=num_results)
            return results

    def llm(self, prompt):
        with tracer.start_as_current_span("llm") as span:
            response = super().llm(prompt)
            return response

    def rag(self, query):
        with tracer.start_as_current_span("rag") as span:
            answer = super().rag(query)
            return answer