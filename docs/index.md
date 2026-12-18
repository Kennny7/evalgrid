# EvalGrid Documentation Index

Welcome to the documentation for **EvalGrid v0.1.0**, the Automated LLM Evaluation & Telemetry Engine.

All guides use plain English, contain zero emojis, and show complete copy-paste commands.

## Reading Map

1. **[User Guide (Start Here for Beginners)](user-guide.md)**
   Exact step-by-step instructions written for non-technical users. Every command includes `uv run` or full PowerShell prefixes so nothing breaks.
2. **[Services Used and Why](services-and-why.md)**
   Plain-English explanation of every single service (TimescaleDB, PgBouncer, YugabyteDB, Redis Streams, Milvus, MinIO, LangGraph, Langfuse, Prometheus, Grafana, ELK, vLLM, Angular), **why** it is included, and the verified `3xxxx` port map.
3. **[Architecture Deep Dive](architecture.md)**
   Expandable Mermaid, block, and tree diagrams covering Multi-Dimensional Scoring, Pairwise A/B Statistics, Synthetic Golden Datasets, Drift Detection, and Dynamic LLM Auto-Tuning.
4. **[Live Demo Playbook](demo-playbook.md)**
   Presenter script showing how to run a live demo in under 10 minutes (API evaluation, live streaming TTFT test, side-by-side A/B regression gate, synthetic dataset generation, and simulated production drift alerts).
5. **[API Reference](api-reference.md)**
   Every REST endpoint with ready-to-run PowerShell and `curl` examples.
6. **[Deployment and Scaling Guide](deployment-and-scaling.md)**
   Docker Compose profiles, memory sizing, horizontal async worker scaling, TimescaleDB hypertables, and vLLM GPU setup.
7. **[Observability and Logging Guide](observability-and-logging.md)**
   Structured JSON logs, tracking dynamic LLM parameter changes (`llm.adapted`), Prometheus metrics, Grafana dashboards, ELK/Kibana queries, and Langfuse traces.
8. **[Security and Authentication Guide](security-and-auth.md)**
   JWT/RBAC login flow, password hashing, safe defaults, secrets management, and non-root containers.
