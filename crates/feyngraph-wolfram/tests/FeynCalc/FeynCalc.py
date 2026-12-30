#!/usr/bin/env python3
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

ROOT = Path(__file__).resolve().parent
KERNEL = "math"
SUCCESS = 10


@dataclass
class Test:
    category: str
    name: str
    path: Path

    @property
    def id(self) -> str:
        return f"{self.category}/{self.name}"


@dataclass
class Result:
    test: Test
    exit_code: int
    duration: float

    @property
    def passed(self) -> bool:
        return self.exit_code == SUCCESS


def discover() -> dict[str, list[Test]]:
    categories: dict[str, list[Test]] = {}
    for path in sorted(ROOT.rglob("*.m")):
        category = "-".join(path.relative_to(ROOT).parts[:-1])
        categories.setdefault(category, []).append(Test(category, path.stem, path))
    return categories


def run(test: Test) -> Result:
    start = time.perf_counter()
    process = subprocess.run(
        [KERNEL, "-script", test.path.name],
        cwd=test.path.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return Result(test, process.returncode, time.perf_counter() - start)


def run_all(tests: list[Test], jobs: int, console: Console) -> list[Result]:
    results: dict[str, Result] = {}
    running: dict[str, None] = {}
    columns = (
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console) as progress, ThreadPoolExecutor(jobs) as executor:
        task = progress.add_task("", total=len(tests))

        def show_running() -> None:
            progress.update(task, description=escape(", ".join(list(running))))

        def run_shown(test: Test) -> Result:
            running[test.id] = None
            show_running()
            return run(test)

        try:
            for future in as_completed([executor.submit(run_shown, test) for test in tests]):
                result = future.result()
                results[result.test.id] = result
                del running[result.test.id]
                show_running()
                progress.advance(task)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        progress.update(task, description="Done")
    return [results[test.id] for test in tests]


def summary(results: list[Result], elapsed: float) -> Table:
    passed = sum(result.passed for result in results)
    table = Table(
        title="FeynCalc tests",
        caption=f"{passed}/{len(results)} passed in {elapsed:.1f} s",
    )
    table.add_column("Category")
    table.add_column("Test")
    table.add_column("Result")
    table.add_column("Time (s)", justify="right")
    for i, result in enumerate(results):
        if result.passed:
            outcome = "[green]PASS[/]"
        elif result.exit_code == 11:
            outcome = "[red]FAIL (unequal)[/]"
        else:
            outcome = f"[red]FAIL (exit {result.exit_code})[/]"
        last_of_category = (
            i + 1 == len(results)
            or results[i + 1].test.category != result.test.category
        )
        table.add_row(
            result.test.category,
            result.test.name,
            outcome,
            f"{result.duration:.1f}",
            end_section=last_of_category,
        )
    return table


def listing(tests: list[Test]) -> Table:
    names: dict[str, list[str]] = {}
    for test in tests:
        names.setdefault(test.category, []).append(test.name)
    table = Table(title="FeynCalc tests", caption=f"{len(tests)} tests", show_lines=True)
    table.add_column("Category", no_wrap=True)
    table.add_column("Number", justify = "center")
    table.add_column("Tests")
    for category, category_names in names.items():
        table.add_row(category, str(len(category_names)), ", ".join(category_names))
    return table


def job_count(value: str) -> int:
    jobs = int(value)
    if jobs < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return jobs


def main() -> int:
    categories = discover()
    parser = argparse.ArgumentParser(
        description="Run the FeynGraph tests against FeynArts+FeynCalc."
    )
    parser.add_argument(
        "categories",
        nargs="*",
        metavar="CATEGORY",
        help=f"categories to run (default: all); available: {', '.join(categories)}",
    )
    parser.add_argument(
        "-j", "--jobs", type=job_count, default=1, metavar="N", help="number of tests to run simultaneously (default: 1)"
    )
    parser.add_argument("--list", action="store_true", help="list the tests by category without running them")
    parser.add_argument("--save-failed", type=Path, metavar="FILE", help="write the IDs of the failed tests to FILE")
    parser.add_argument("--from-file", type=Path, metavar="FILE", help="run only the tests whose IDs are listed in FILE")
    args = parser.parse_args()
    if args.categories and args.from_file:
        parser.error("categories cannot be combined with --from-file")
    unknown = [category for category in args.categories if category not in categories]
    if unknown:
        parser.error(
            f"unknown category: {', '.join(unknown)} (available: {', '.join(categories)})"
        )
    selected = dict.fromkeys(args.categories or categories)
    tests = [test for category in selected for test in categories[category]]
    if args.from_file:
        try:
            ids = dict.fromkeys(line.strip() for line in args.from_file.read_text().splitlines() if line.strip())
        except OSError as error:
            parser.error(f"cannot read {args.from_file}: {error.strerror}")
        by_id = {test.id: test for test in tests}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            parser.error(f"unknown test ID: {', '.join(unknown)}")
        tests = [by_id[i] for i in ids]

    console = Console()
    if args.list:
        console.print(listing(tests) if tests else "No tests to list.")
        return 0
    start = time.perf_counter()
    results = run_all(tests, args.jobs, console) if tests else []
    elapsed = time.perf_counter() - start
    console.print(summary(results, elapsed) if results else "No tests to run.")
    if args.save_failed:
        args.save_failed.write_text("".join(f"{result.test.id}\n" for result in results if not result.passed))
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
