"""Typer command-line interface for EvalGrid (v0.1.0)."""

from __future__ import annotations

import json

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from evalgrid import __version__
from evalgrid.config import get_settings
from evalgrid.datasets.drift_monitor import evaluate_drift
from evalgrid.datasets.public_loader import seed_all_demo_data
from evalgrid.datasets.synthetic_generator import generate_synthetic_cases
from evalgrid.runtime import build_runtime
from evalgrid.scoring.pairwise import run_pairwise_ab_test
from evalgrid.worker import run_worker_forever

app = typer.Typer(
    name="evalgrid",
    help="EvalGrid - Automated LLM Evaluation & Telemetry Engine CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed EvalGrid version."""
    console.print(f"evalgrid v{__version__}")


@app.command()
def serve(
    host: str = typer.Option(None, help="Bind address (defaults to EVALGRID_HOST)."),
    port: int = typer.Option(None, help="Bind port (defaults to EVALGRID_PORT / 38000)."),
    reload: bool = typer.Option(False, help="Enable hot reload for local development."),
) -> None:
    """Start the EvalGrid FastAPI server and interactive Swagger UI."""
    settings = get_settings()
    bind_host = host or settings.evalgrid_host
    bind_port = port or settings.evalgrid_port
    console.print(f"Starting EvalGrid API v{__version__} at http://{bind_host}:{bind_port}")
    uvicorn.run("evalgrid.api.app:create_app", factory=True, host=bind_host, port=bind_port, reload=reload)


@app.command()
def worker() -> None:
    """Start the standalone async Redis Streams grading worker."""
    console.print(f"Starting EvalGrid async grading worker v{__version__}...")
    run_worker_forever()


@app.command()
def seed(
    force_download: bool = typer.Option(
        False, "--force-download", help="Re-download SQuAD v1.1 and TruthfulQA datasets from the internet."
    ),
) -> None:
    """Download public benchmark datasets and seed golden suites & baseline history."""
    rt = build_runtime(auto_seed=False, probe_llm=True)
    summary = seed_all_demo_data(
        rt.settings, rt.db, rt.object_store, rt.vector_index, rt.pipeline, force_download=force_download
    )
    console.print_json(data=summary)


@app.command()
def evaluate(
    prompt: str = typer.Option(..., "--prompt", help="User question sent to the LLM."),
    response: str = typer.Option(..., "--response", help="Candidate LLM response to grade."),
    context: list[str] | None = typer.Option(None, "--context", help="Retrieved context passage (repeatable)."),
    expected: str = typer.Option("", "--expected", help="Ground-truth expected answer."),
    model: str = typer.Option("Gemma-4-26B-A4B", "--model", help="Model name label for telemetry."),
    llm_judge: bool = typer.Option(False, "--llm-judge", help="Blend active LLM-as-a-Judge score."),
) -> None:
    """Score a single LLM response across deterministic and semantic metrics."""
    rt = build_runtime(auto_seed=False, probe_llm=llm_judge)
    result = rt.pipeline.run(
        {
            "source": "cli",
            "prompt": prompt,
            "response": response,
            "contexts": list(context or []),
            "expected_answer": expected,
            "model_name": model,
            "use_llm_judge": llm_judge,
            "persist": True,
        }
    )
    console.print_json(data=result)


@app.command("ab-test")
def ab_test(
    dataset_id: str = typer.Option("ds-squad-rag", "--dataset-id", help="Golden dataset ID."),
    mode: str = typer.Option("simulated", "--mode", help="Execution mode: simulated or live_llm."),
    variant_a: str = typer.Option("baseline_verbose_noisy", "--variant-a", help="Variant A style or live model name."),
    variant_b: str = typer.Option("grounded_concise", "--variant-b", help="Variant B style or live model name."),
    max_cases: int = typer.Option(8, "--max-cases", help="Maximum golden cases to evaluate."),
) -> None:
    """Run a statistical pairwise A/B regression test and print the win-rate report."""
    rt = build_runtime(auto_seed=True, probe_llm=(mode == "live_llm"))
    report = run_pairwise_ab_test(
        dataset_id=dataset_id,
        db=rt.db,
        pipeline=rt.pipeline,
        object_store=rt.object_store,
        llm=rt.llm,
        variant_a_model=variant_a,
        variant_b_model=variant_b,
        execution_mode=mode,
        max_cases=max_cases,
    )
    console.print_json(data=report)


@app.command()
def synthetic(
    max_cases: int = typer.Option(5, "--max-cases", help="Maximum synthetic cases to create."),
    threshold: float = typer.Option(0.78, "--threshold", help="Flag evaluations scoring below this threshold."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Use deterministic grounded extractor only."),
) -> None:
    """Generate synthetic golden test cases from logged failures and edge cases."""
    rt = build_runtime(auto_seed=True, probe_llm=(not no_llm))
    res = generate_synthetic_cases(
        db=rt.db,
        vector_index=rt.vector_index,
        object_store=rt.object_store,
        llm=rt.llm,
        max_cases=max_cases,
        score_threshold=threshold,
        use_llm=(not no_llm),
    )
    console.print_json(data=res)


@app.command("drift-check")
def drift_check(
    persist: bool = typer.Option(True, "--persist/--no-persist", help="Persist triggered alerts."),
) -> None:
    """Evaluate production score/latency/cost drift between baseline and recent windows."""
    rt = build_runtime(auto_seed=True, probe_llm=False)
    res = evaluate_drift(rt.settings, rt.db, persist_alerts=persist)
    console.print_json(data=res)


@app.command("probe-llm")
def probe_llm() -> None:
    """Probe primary and fallback LLM endpoints and display dynamic adaptations."""
    rt = build_runtime(auto_seed=False, probe_llm=True)
    console.print_json(data=rt.llm.profile.to_dict())


@app.command()
def status() -> None:
    """Display connectivity status for database, queue, vector store, object store, and LLM."""
    rt = build_runtime(auto_seed=False, probe_llm=True)
    table = Table(title=f"EvalGrid v{__version__} System Status")
    table.add_column("Subsystem", style="cyan")
    table.add_column("Details", style="green")
    info = rt.integrations_status()
    table.add_row("Backend Mode", str(info["mode"]))
    table.add_row("Primary DB", json.dumps(info["database"]))
    table.add_row("Queue / Streams", json.dumps(info["queue"]))
    table.add_row("Vector Index", json.dumps(info["vector_index"]))
    table.add_row("Object Store", json.dumps(info["object_store"]))
    table.add_row("Embeddings", json.dumps(info["embeddings"]))
    table.add_row("Active LLM", f"{rt.llm.profile.status} | {rt.llm.profile.active_model} @ {rt.llm.profile.active_base_url}")
    table.add_row("Token Mode", f"{rt.llm.profile.token_mode} (max_tokens={rt.llm.profile.effective_max_tokens or 'unlimited'}, ctx={rt.llm.profile.context_window})")
    console.print(table)


@app.command("simulate-traffic")
def simulate_traffic(
    count: int = typer.Option(8, "--count", help="Number of drifted sample requests to evaluate."),
) -> None:
    """Inject simulated drifted traffic locally and trigger drift detection alerts."""
    rt = build_runtime(auto_seed=True, probe_llm=False)
    for i in range(count):
        rt.pipeline.run(
            {
                "source": "cli_drift_sim",
                "model_name": "prod-llm-v2-regressed",
                "prompt_version": "v2.0-unverified",
                "prompt": f"Summarize SLA report #{i+1}.",
                "contexts": ["Payments API achieved 99.92% uptime in Q3."],
                "expected_answer": "Payments API achieved 99.92% uptime in Q3.",
                "response": "Uptime collapsed to 11% in 2029 with zero servers online.",
                "ttft_ms": 1150.0,
                "total_latency_ms": 3400.0,
                "prompt_tokens": 200,
                "completion_tokens": 600,
                "use_llm_judge": False,
                "persist": True,
            }
        )
    res = evaluate_drift(rt.settings, rt.db, persist_alerts=True)
    console.print_json(data=res)
