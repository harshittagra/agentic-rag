"""Locust load-test user for AgentRAG (5 / 10 / 20 concurrent users)."""

from locust import HttpUser, between, task


class AgentRAGUser(HttpUser):
    wait_time = between(1.0, 2.0)

    @task
    def ask_question(self) -> None:
        self.client.post(
            "/query",
            json={"question": "What is the primary mirror diameter of JWST?"},
            timeout=35,
        )
