"""Run the development-only evaluation suites with ``python -m tests.evals``."""

import argparse
import asyncio
import hashlib
import json
import logging
import multiprocessing
import os
import time

from datetime import UTC, datetime
from multiprocessing.connection import wait
from pathlib import Path

from pydantic_evals import Dataset

from lumen.evals.bird import bird_source, database_path, download_questions
from lumen.evals.cases import DEFAULT_SCORING
from lumen.evals.runner import (
    artifacts_path, case_fingerprint, evaluate, run_settings,
)
from lumen.evals.scoring import APPLICABILITY
from lumen.evals.subjects import (
    DEFAULT_SUBJECT, OPTIONAL_SUBJECTS, SUBJECTS, effective_scoring,
    resolve_subject, subject_spec,
)

from .bird_runner import default_api, failed_bird_case, run_bird_case_process
from .cases import (
    BIRD_SAMPLE_IDS, BIRD_STRATIFIED_IDS, DATASET, QUESTION_IDS, QUESTION_URL,
    SUITE_INSTRUCTIONS, bird_dataset, documents, source,
)

RESULTS = Path(__file__).parent / "results"
LOG = logging.getLogger(__name__)
OFFLINE_DOCUMENTS = "pixi run -e test-314 pytest tests/evals/test_documents.py"


def runnable_cases(dataset, subject, documents_factory):
    """
    The cases of ``dataset`` that ``subject`` can run on the model it built,
    and the names of the document cases it cannot: a subject whose
    ``supports_documents`` is False, e.g. FlowDash on a live model, runs
    those only offline.
    """
    if documents_factory is None or getattr(subject, "supports_documents", True):
        return dataset, []
    offline = [case.name for case in dataset.cases if documents_factory(case.inputs)]
    cases = [case for case in dataset.cases if case.name not in offline]
    return Dataset(name=dataset.name, cases=cases, evaluators=dataset.evaluators), offline


def main():
    parser = argparse.ArgumentParser(description="Run Lumen's AI evaluations")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--provider", choices=["openai", "openrouter", "ollama"], default="openai",
                        help="ollama runs a model on a local Ollama server ($OLLAMA_BASE_URL or http://127.0.0.1:11434), "
                             "only with --subject flowdash")
    parser.add_argument("--api", choices=["chat_completions", "responses"],
                        help="API primitive (default: responses for openai, chat_completions for openrouter)")
    parser.add_argument("--suite", choices=["local", "bird"], default="local")
    parser.add_argument("--bird-questions", type=Path, help="Pinned BIRD Mini-Dev SQLite JSON file")
    parser.add_argument("--bird-databases", type=Path, help="Extracted BIRD Mini-Dev database directory")
    parser.add_argument("--bird-all", action="store_true", help="Run all 500 Mini-Dev SQLite questions (requires --suite bird)")
    parser.add_argument("--bird-stratified", action="store_true", help="Run 33 fixed all-pass, mixed, and all-fail BIRD cases")
    parser.add_argument("--bird-sample", action="store_true", help="Run 100 fixed all-pass, mixed, and all-fail BIRD cases")
    parser.add_argument("--download-bird-questions", type=Path, help="Download pinned Mini-Dev question JSON and exit")
    parser.add_argument("--case", help="Run one case by name")
    parser.add_argument("--bird-ids", type=int, nargs="+", help="Run specified Mini-Dev question IDs through the parallel BIRD runner")
    parser.add_argument("--output", type=Path, help="Result file (defaults to a timestamped file in tests/evals/results)")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted parallel BIRD run using --output")
    parser.add_argument("--workers", type=int, default=18, help="Concurrent isolated BIRD workers (default: 18)")
    parser.add_argument("--subject", default=DEFAULT_SUBJECT,
                        help=f"Subject under evaluation: a registered name ({', '.join(sorted({*SUBJECTS, *OPTIONAL_SUBJECTS}))}) "
                             f"or package.module:Class (default: {DEFAULT_SUBJECT})")
    parser.add_argument("--scoring", choices=["all", "outcome"], default=DEFAULT_SCORING,
                        help="Score all checks, or outcome checks only with architecture checks as diagnostics (default: all)")
    args = parser.parse_args()
    if args.download_bird_questions:
        download_questions(args.download_bird_questions, QUESTION_URL)
        return
    if (args.bird_all or args.bird_stratified or args.bird_sample or args.bird_ids) and args.suite != "bird":
        parser.error("BIRD case selection requires --suite bird")
    if sum(bool(option) for option in (args.bird_all, args.bird_stratified, args.bird_sample, args.bird_ids)) > 1:
        parser.error("--bird-all, --bird-stratified, --bird-sample and --bird-ids are mutually exclusive")
    if args.resume and (not (args.bird_all or args.bird_stratified or args.bird_sample or args.bird_ids) or not args.output):
        parser.error("--resume requires parallel BIRD case selection and --output")
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    try:
        subject = resolve_subject(args.subject)
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        parser.error(f"Invalid --subject: {exc}")
    scoring = effective_scoring(subject, args.scoring)

    instructions, instruction_version = SUITE_INSTRUCTIONS[args.suite]
    dataset = DATASET
    source_factory = source
    documents_factory = documents
    fixtures = None
    if args.suite == "bird":
        if not args.bird_questions or not args.bird_databases:
            parser.error("--bird-questions and --bird-databases are required for BIRD")
        if not args.bird_questions.is_file():
            parser.error(f"BIRD question file not found: {args.bird_questions}; download it with --download-bird-questions")
        if not args.bird_databases.is_dir():
            parser.error(f"BIRD database directory not found: {args.bird_databases}; extract Mini-Dev first")
        if args.bird_all:
            ids = ()
        elif args.bird_stratified:
            ids = tuple(question_id for group in BIRD_STRATIFIED_IDS.values() for question_id in group)
        elif args.bird_sample:
            ids = tuple(question_id for group in BIRD_SAMPLE_IDS.values() for question_id in group)
        elif args.bird_ids:
            ids = tuple(args.bird_ids)
        else:
            ids = QUESTION_IDS
        dataset = bird_dataset(args.bird_questions, args.bird_databases, ids)
        source_factory = lambda inputs: bird_source(database_path(args.bird_databases, inputs.fixture.removeprefix("bird:")))
        documents_factory = None

    key = None if args.provider == "ollama" else os.environ.get(
        "OPENROUTER_API_KEY" if args.provider == "openrouter" else "OPENAI_API_KEY")
    if args.provider == "ollama" and subject.name != "flowdash":
        parser.error("--provider ollama needs --subject flowdash")
    if not key and args.provider != "ollama" and getattr(subject, "requires_api_key", True):
        parser.error(f"A {args.provider} API key is required for live evaluations")

    llm = subject.build_model(args.model, provider=args.provider, api_key=key, api=args.api, instructions=instructions)
    if args.suite == "local":
        dataset, offline = runnable_cases(dataset, subject, documents_factory)
        if args.case in offline:
            parser.error(f"{args.case} is a document case, which --subject {subject.name} only runs offline "
                         f"on a FunctionModel or cassette; run the document cases with `{OFFLINE_DOCUMENTS}`")
        if offline and not args.case:
            LOG.warning("Skipping the document cases %s: --subject %s runs them only offline, see `%s`",
                        ", ".join(offline), subject.name, OFFLINE_DOCUMENTS)
        fixtures = {case.inputs.fixture: source(case.inputs).tables for case in dataset.cases}
    # After build_model, so a subject can record the settings its model gets.
    settings = run_settings(subject=subject.name, scoring=scoring, subject_settings=getattr(subject, "settings", None))
    output = args.output or RESULTS / f"{args.model.replace('/', '-')}-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    if args.bird_all or args.bird_stratified or args.bird_sample or args.bird_ids:
        summary = run_all_bird(dataset, output, args.bird_questions, args.bird_databases,
                               args.model, args.provider, key, args.resume, args.workers,
                               instructions=instructions, instruction_version=instruction_version,
                               settings=settings, api=args.api,
                               subject=subject_spec(subject))
        LOG.warning("BIRD run summary: %s", summary)
        if summary["failed"] or summary["unscorable"]:
            raise SystemExit(1)
        return
    report = asyncio.run(evaluate(llm, dataset, source_factory, output, args.case, documents_factory,
                                  fixtures, instruction_version=instruction_version, settings=settings,
                                  subject=subject, scoring=scoring, instructions=instructions))
    report.print()
    not_applicable = [case.name for case in report.cases if APPLICABILITY in case.labels]
    if not_applicable:
        LOG.warning("Not applicable to subject %r with %s scoring: %s", subject.name, scoring, ", ".join(not_applicable))
    if report.failures or any(not all(result.value for result in case.assertions.values()) for case in report.cases):
        raise SystemExit(1)


def run_all_bird(dataset, output, questions, databases, model, provider, key, resume, workers,
                 worker=run_bird_case_process, case_timeout=240, instructions="", instruction_version="",
                 settings=None, api=None, subject=None):
    """
    Checkpoint a contiguous prefix while evaluating cases in separate workers.

    ``settings`` is passed to each worker and is part of the fingerprint, so a
    resumed run cannot mix results produced with different settings.
    ``subject`` is a registered name or ``package.module:Class`` spec, by
    default the subject named in ``settings``; workers import it by spec.
    """
    api = api or default_api(provider)
    settings = settings or {}
    resolved = resolve_subject(subject or settings.get("subject"))
    settings = run_settings(settings, resolved.name, effective_scoring(resolved, settings.get("scoring")),
                            settings.get("subject_settings") or getattr(resolved, "settings", None))
    spec = subject_spec(resolved)
    subject_fingerprint = resolved.fingerprint()
    fingerprint = case_fingerprint(dataset.cases, {"bird_questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest()},
                                   instructions, instruction_version, settings, subject_fingerprint)
    previous = None
    if output.exists():
        if not resume:
            raise FileExistsError(f"Result exists: {output}; pass --resume to continue")
        previous = json.loads(output.read_text(encoding="utf-8"))
        meta = previous["run"]
        if meta["case_fingerprint"] != fingerprint or meta["model"] != model or meta["api"] != api or meta.get("provider") != provider:
            raise ValueError("Existing result has a different case set, settings, model, or API")
        expected = [case.name for case in dataset.cases]
        recorded = [case["name"] for case in previous["cases"]]
        if recorded != expected[:len(recorded)]:
            raise ValueError("Existing result cases are not a prefix of the requested suite")

    completed = len(previous["cases"]) if previous else 0
    context = multiprocessing.get_context("spawn")
    active = {}
    ready = {}
    next_start = completed + 1
    next_save = completed + 1
    try:
        while next_save <= len(dataset.cases):
            while len(active) < workers and next_start <= len(dataset.cases):
                receiver, sender = context.Pipe(duplex=False)
                case = dataset.cases[next_start - 1]
                args = (next_start, case, databases, model, provider, key, output, instructions, instruction_version,
                        settings, api, spec)
                process = context.Process(target=worker, args=(args, sender))
                process.start()
                sender.close()
                active[next_start] = (process, receiver, time.monotonic())
                next_start += 1

            readable = wait([receiver for _, receiver, _ in active.values()], timeout=1)
            for index, (process, receiver, started) in list(active.items()):
                if receiver not in readable and time.monotonic() - started < case_timeout and process.is_alive():
                    continue
                # A worker can send and exit after wait() returned, so check the pipe
                # itself before recording a missing result.
                if receiver in readable or receiver.poll():
                    try:
                        result = receiver.recv()
                    except EOFError:
                        result = failed_bird_case(dataset.cases[index - 1].name, "Worker exited without a result")
                else:
                    result = failed_bird_case(dataset.cases[index - 1].name, f"Case exceeded the {case_timeout:g}s wall-clock limit" if process.is_alive() else "Worker exited without a result")
                    if process.is_alive():
                        process.terminate()
                receiver.close()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
                ready[index] = result
                del active[index]

            while next_save in ready:
                result = ready.pop(next_save)
                index = next_save
                next_save += 1
                if previous is None:
                    previous = {"run": dict(result["run"]), "cases": [], "failures": []}
                    previous["run"].update(dataset=dataset.name, case_fingerprint=fingerprint,
                                           question_count=len(dataset.cases), suite_instructions=instructions,
                                           instruction_version=instruction_version, model=model,
                                           api=api, provider=provider, settings=settings,
                                           subject=resolved.name, subject_fingerprint=subject_fingerprint,
                                           scoring=settings.get("scoring", DEFAULT_SCORING))
                if result.get("artifacts"):
                    with artifacts_path(output).open("a", encoding="utf-8") as sidecar:
                        sidecar.writelines(json.dumps(line, default=str) + "\n" for line in result["artifacts"])
                previous["cases"].extend(result["cases"])
                previous["failures"].extend(result["failures"])
                output.parent.mkdir(parents=True, exist_ok=True)
                checkpoint = output.with_suffix(".checkpoint.json")
                checkpoint.write_text(json.dumps(previous, indent=2), encoding="utf-8")
                checkpoint.replace(output)
                last = result["cases"][0]
                status = ("unscorable" if "execution_accuracy" not in last["assertions"]
                          else "pass" if last["assertions"]["execution_accuracy"] else "fail")
                LOG.warning("BIRD %s/%s: %s %s", index, len(dataset.cases), last["name"], status)
    finally:
        for process, receiver, _ in active.values():
            receiver.close()
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
    cases = previous["cases"] if previous else []
    return {"completed": len(cases), "total": len(dataset.cases),
            "correct": sum(case["assertions"].get("execution_accuracy", False) for case in cases),
            "unscorable": sum("execution_accuracy" not in case["assertions"] for case in cases),
             "failed": len(previous["failures"]) if previous else 0}


if __name__ == "__main__":
    main()
