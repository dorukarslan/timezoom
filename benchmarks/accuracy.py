"""Do models answer better with timezoom than with CSV or a summary?

    python benchmarks/accuracy.py --model openai:MODEL=0.5/2         # only estimates the cost
    python benchmarks/accuracy.py --model openai:MODEL=0.5/2 --run --max-usd 3
    python benchmarks/accuracy.py --report

The numbers after ``=`` are the prices of a million input and output tokens in USD. Needs
``langchain``, the integration package of each provider and its API key in the environment.
Answers are saved one by one, and a second run only asks what is still missing.
"""

import argparse
import json
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any

import pandas as pd
from measurements import count_tokens
from questions import Question, Recording, make_questions, make_recordings, read_answer

from timezoom import Lens, __version__

RESULTS = Path(__file__).parent / "results"
SYSTEM = (
    "You answer questions about a recording of time series with one sample per second. "
    "Use only the data you are given. If you are not sure, give your best answer. "
    "End with a line that contains only 'ANSWER: ' and the answer in the requested format."
)
CSV_TOKENS = 20_000  # a whole short recording fits; of a long one, as many rows as possible
SUMMARY_TOKENS = 5_000
MAX_STEPS = 25  # of the agent; a model call and its tool calls are two steps

# For the estimate only. The real usage is what the provider reports.
_ASSUMED_CALLS = 4
_ASSUMED_OUTPUT = {"csv": 600, "summary": 600, "timezoom": 900}


@dataclass(frozen=True)
class Model:
    name: str
    input_price: float  # USD per million tokens
    output_price: float

    @classmethod
    def parse(cls, text: str) -> "Model":
        try:
            name, prices = text.rsplit("=", 1)
            input_price, output_price = map(float, prices.split("/"))
        except ValueError:
            raise argparse.ArgumentTypeError("write it as provider:model=INPUT/OUTPUT, in USD") from None
        return cls(name, input_price, output_price)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6


# ------------------------------------------------- what the model gets to see


def as_csv(recording: Recording) -> str:
    """The whole recording if it fits, otherwise evenly spaced rows."""
    step = 1
    while count_tokens(text := recording.data.iloc[::step].to_csv()) > CSV_TOKENS:
        step += max(1, step // 20)
    note = "every row" if step == 1 else f"only every {step}th row, because the whole recording does not fit"
    return f"The recording as CSV ({note}). Units: {recording.units}\n\n{text}"


def as_summary(recording: Recording) -> str:
    """Statistics of the whole recording and of equally long parts."""
    data = recording.data
    numbers = data.select_dtypes("number")
    states = data.columns.difference(numbers.columns)
    count = 400
    while True:
        part = (pd.RangeIndex(len(data)) * count // len(data)).to_numpy()
        table = numbers.groupby(part).agg(["mean", "min", "max"]).round(1)
        table.columns = [" ".join(column) for column in table.columns]
        for state in states:
            table[f"{state} (most frequent)"] = data[state].groupby(part).agg(lambda labels: labels.mode()[0])
        table.index = pd.Index(data.index.to_series().groupby(part).first(), name="start")
        text = (
            f"Statistics of the whole recording. Units: {recording.units}\n\n"
            f"{numbers.describe().round(2).to_csv()}"
            f"\nStatistics of {count} equally long parts:\n\n{table.to_csv()}"
        )
        if count_tokens(text) <= SUMMARY_TOKENS:
            return text
        count = count * 19 // 20


def open_lens(recording: Recording) -> Lens:
    return Lens(recording.data, units=recording.units)


TEXTS: dict[str, Callable[[Recording], str]] = {"csv": as_csv, "summary": as_summary}
Rows = list[dict[str, Any]]
FORMATS = (*TEXTS, "timezoom")


# --------------------------------------------------------------------- asking


@dataclass(frozen=True)
class Task:
    model: Model
    format: str
    question: Question

    @property
    def key(self) -> tuple[str, str, str]:
        return self.model.name, self.format, self.question.id


class Contexts:
    """The text or the tools for each recording, prepared once."""

    def __init__(self, recordings: Iterable[Recording]) -> None:
        recordings = list(recordings)
        self._texts = {(name, id(r)): make(r) for name, make in TEXTS.items() for r in recordings}
        self._lenses = {id(r): open_lens(r) for r in recordings}

    def prompt(self, task: Task) -> str:
        question = f"{task.question.text}\nAnswer with {task.question.answer_format}."
        text = self._texts.get((task.format, id(task.question.recording)))
        return question if text is None else f"{text}\n{question}"

    def lens(self, task: Task) -> Lens | None:
        return self._lenses[id(task.question.recording)] if task.format == "timezoom" else None


def ask(chat_model: Any, prompt: str, lens: Lens | None) -> dict[str, Any]:
    """The reply and what it took. An agent that never finishes has no answer."""
    from langchain.agents import create_agent
    from langgraph.errors import GraphRecursionError

    from timezoom.langchain import langchain_tools

    agent = create_agent(chat_model, tools=langchain_tools(lens) if lens else [], system_prompt=SYSTEM)
    messages: list[Any] = []
    finished = True
    try:
        request = {"messages": [{"role": "user", "content": prompt}]}
        for state in agent.stream(request, {"recursion_limit": MAX_STEPS}, stream_mode="values"):
            messages = state["messages"]
    except GraphRecursionError:
        finished = False
    usages = [message.usage_metadata or {} for message in messages if message.type == "ai"]
    return {
        "reply": messages[-1].text if finished else "",
        "calls": [
            {"tool": call["name"], **call["args"]}
            for message in messages
            for call in getattr(message, "tool_calls", ())
        ],
        "input_tokens": sum(usage.get("input_tokens", 0) for usage in usages),
        "output_tokens": sum(usage.get("output_tokens", 0) for usage in usages),
    }


def run(
    tasks: list[Task],
    contexts: Contexts,
    max_usd: float,
    path: Path,
    workers: int,
    make_model: Callable[[str], Any],
) -> None:
    """Ask everything that has no saved answer yet, until the money is spent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {(row["model"], row["format"], row["question"]) for row in load(path)}
    models = {name: make_model(name) for name in {task.model.name for task in tasks}}
    lock = threading.Lock()
    spent = 0.0
    failures: list[str] = []

    def work(task: Task) -> None:
        nonlocal spent
        with lock:
            if spent >= max_usd or len(failures) >= 5:
                return
        try:
            result = ask(models[task.model.name], contexts.prompt(task), contexts.lens(task))
        except Exception as error:  # of the provider; the question stays open for the next run
            with lock:
                failures.append(f"{' '.join(task.key)}: {type(error).__name__}: {str(error)[:200]}")
            return
        answer = read_answer(result["reply"])
        question = task.question
        row = {
            "timezoom": __version__,
            "model": task.model.name,
            "format": task.format,
            "question": question.id,
            "length": question.recording.length,
            "kind": question.kind,
            "truth": question.truth,
            "answer": answer,
            "correct": answer is not None and question.is_correct(answer),
            "usd": task.model.cost(result["input_tokens"], result["output_tokens"]),
            **result,
        }
        with lock:
            spent += row["usd"]
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, [task for task in tasks if task.key not in saved]))
    missing = len(
        {task.key for task in tasks} - {(r["model"], r["format"], r["question"]) for r in load(path)}
    )
    print(f"Spent about ${spent:.2f}. {missing} of {len(tasks)} questions are still open.")
    for failure in failures:
        print(f"  failed: {failure}")


# ------------------------------------------------------------ cost and results


def estimate(tasks: list[Task], contexts: Contexts) -> None:
    """Exact for the texts, a guess for the tools: nobody knows how often a model will call them."""
    totals: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0, 0.0])
    sizes: dict[str, int] = {}
    for task in tasks:
        prompt = contexts.prompt(task)
        if prompt not in sizes:
            sizes[prompt] = count_tokens(SYSTEM + prompt)
        tokens = sizes[prompt]
        if lens := contexts.lens(task):
            definitions = count_tokens(json.dumps(lens.tools("openai")))
            answers = count_tokens(lens.overview()) * sum(range(_ASSUMED_CALLS + 1))
            tokens = (tokens + definitions) * (_ASSUMED_CALLS + 1) + answers
        total = totals[task.model.name, task.format]
        total[0] += 1
        total[1] += tokens
        total[2] += task.model.cost(tokens, _ASSUMED_OUTPUT[task.format])
    _print_table(
        ["model", "format", "questions", "input tokens", "USD"],
        [[*key, str(n), f"{tokens:,}", f"{usd:.2f}"] for key, (n, tokens, usd) in totals.items()],
    )
    print(f"\nEstimated total: ${sum(usd for _, _, usd in totals.values()):.2f}. Nothing was sent.")
    print("Models that think before they answer cost more. Use --run with --max-usd to start.")


def load(path: Path) -> Rows:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def report(rows: Rows) -> None:
    """Only questions that were answered with every format, so that all are compared on the same ones."""
    formats: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        formats[row["model"], row["question"]].add(row["format"])
    complete = [row for row in rows if formats[row["model"], row["question"]] == set(FORMATS)]
    print(f"{len(complete)} of {len(rows)} saved answers are to questions asked with every format.")
    for title, field in (("By length of the recording", "length"), ("By kind of question", "kind")):
        groups: dict[tuple[str, str], dict[str, Rows]] = defaultdict(lambda: defaultdict(list))
        for row in complete:
            groups[row["model"], row[field]][row["format"]].append(row)
            if field == "length":
                groups[row["model"], "all"][row["format"]].append(row)
        print(f"\n{title}: correct answers (95% interval), mean tokens per question\n")
        _print_table(
            ["model", field, *FORMATS],
            [[*key, *(_summarize(cells[name]) for name in FORMATS)] for key, cells in groups.items()],
        )


def _summarize(rows: Rows) -> str:
    correct, count = sum(row["correct"] for row in rows), len(rows)
    low, high = wilson(correct, count)
    tokens = sum(row["input_tokens"] + row["output_tokens"] for row in rows) / count
    return f"{correct}/{count} ({low:.0%} to {high:.0%}), {tokens:,.0f}"


def wilson(correct: int, count: int, z: float = 1.96) -> tuple[float, float]:
    share = correct / count
    center = share + z * z / (2 * count)
    margin = z * sqrt(share * (1 - share) / count + z * z / (4 * count * count))
    scale = 1 + z * z / count
    return max(0.0, (center - margin) / scale), min(1.0, (center + margin) / scale)


def _print_table(header: list[str], rows: Iterable[list[str]]) -> None:
    for row in [header, ["---"] * len(header), *rows]:
        print(f"| {' | '.join(row)} |")


def make_tasks(models: list[Model], recordings: list[Recording], seed: int) -> list[Task]:
    questions = [question for recording in recordings for question in make_questions(recording, seed)]
    return [Task(model, name, question) for question in questions for model in models for name in FORMATS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", type=Model.parse, action="append", default=[], help="provider:model=INPUT/OUTPUT"
    )
    parser.add_argument("--run", action="store_true", help="ask the models; costs money")
    parser.add_argument("--max-usd", type=float, help="stop asking when this much is spent in this run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true", help="only print the saved results")
    parser.add_argument(
        "--seed", type=int, default=1, help="another seed gives other recordings and questions"
    )
    options = parser.parse_args()
    results = RESULTS / f"accuracy-seed{options.seed}.jsonl"
    if not options.report:
        if not options.model:
            parser.error("give at least one --model, or --report")
        if options.run and not options.max_usd:
            parser.error("--run needs --max-usd")
        recordings = list(make_recordings(options.seed))
        contexts, tasks = Contexts(recordings), make_tasks(options.model, recordings, options.seed)
        if not options.run:
            estimate(tasks, contexts)
            return
        from langchain.chat_models import init_chat_model

        run(tasks, contexts, options.max_usd, results, options.workers, init_chat_model)
    report(load(results))


if __name__ == "__main__":
    main()
