"""Command line: ``wefix COMMAND [options]`` (see docs/REPRODUCE.md)."""

from __future__ import annotations

import argparse
import logging
import sys
from abc import ABC, abstractmethod
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, override

from ._paths import Workspace
from ._pipeline import VARIANT, SettingPipeline
from ._report import ResultTable, RetrievalTable
from ._settings import BENCHMARK, MAIN_BACKBONES, Backbone, Setting
from .benchmarks import load_benchmark

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

log = logging.getLogger(__name__)

_BASE = "base"


class BaseCommand(ABC):
    """One subcommand.

    Class attributes:
        name: Word typed on the command line.
        help: One-line description.
    """

    name: ClassVar[str]
    help: ClassVar[str]

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Add the command's own options."""

    @abstractmethod
    def execute(self, args: argparse.Namespace) -> None:
        """Run with parsed arguments."""

    @staticmethod
    def add_settings(parser: argparse.ArgumentParser) -> None:
        """Options that choose benchmarks and backbones."""
        parser.add_argument(
            "--benchmark", nargs="+", type=BENCHMARK, default=list(BENCHMARK), metavar="NAME"
        )
        BaseCommand.add_backbones(parser, MAIN_BACKBONES)

    @staticmethod
    def add_backbones(parser: argparse.ArgumentParser, default: Sequence[Backbone]) -> None:
        """Option that chooses backbones; ``default`` are those of the paper's table."""
        parser.add_argument(
            "--backbone",
            nargs="+",
            type=Backbone.parse,
            default=list(default),
            metavar="ARCH/PRETRAINING",
            help=f"e.g. ViT-B-32/openai; default: the {len(default)} backbones of the paper",
        )

    @staticmethod
    def workspace(args: argparse.Namespace) -> Workspace:
        """Folders given on the command line."""
        return Workspace(args.data, args.artifacts, args.results)

    @classmethod
    def pipelines(cls, args: argparse.Namespace) -> Iterator[SettingPipeline]:
        """One pipeline per requested setting; each is released before the next."""
        for benchmark, backbone in product(args.benchmark, args.backbone):
            setting = Setting(benchmark, backbone)
            yield SettingPipeline(setting, cls.workspace(args), args.device, args.workers)


class RunCommand(BaseCommand):
    """The unedited model, WeFix and WeFix+ (Tab. 1, Supp. Tabs. 7 to 10)."""

    name = "run"
    help = "name, locate, remove and evaluate"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        self.add_settings(parser)
        choices = [_BASE, *(variant.value for variant in VARIANT)]
        parser.add_argument("--method", nargs="+", choices=choices, default=choices)

    @override
    def execute(self, args: argparse.Namespace) -> None:
        for run in self.pipelines(args):
            for method in args.method:
                if method == _BASE:
                    run.baseline()
                else:
                    run.run(VARIANT(method))


class BaselineCommand(BaseCommand):
    """The comparison methods of Tab. 1."""

    name = "baseline"
    help = "evaluate the comparison methods"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        from .baselines import BASELINES

        self.add_settings(parser)
        parser.add_argument("--method", nargs="+", choices=BASELINES, default=list(BASELINES))
        parser.add_argument(
            "--search-ttr", action="store_true", help="repeat TTR's 36-point search (hours)"
        )

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .baselines import BASELINES, TTR, BaselineRunner

        for backbone in args.backbone:
            runner = BaselineRunner(backbone, self.workspace(args), args.device, args.workers)
            for name in args.method:
                method = TTR(search=args.search_ttr) if name == TTR.name else BASELINES[name]()
                runner.run(method, args.benchmark)


class RetrieveCommand(BaseCommand):
    """Face retrieval, Tab. 2."""

    name = "retrieve"
    help = "bias and precision of face retrieval"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        from .retrieval import POOL, RETRIEVAL_BACKBONES, RETRIEVERS

        self.add_backbones(parser, RETRIEVAL_BACKBONES)
        parser.add_argument("--method", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
        parser.add_argument("--pool", nargs="+", type=POOL, choices=list(POOL), default=list(POOL))

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .retrieval import RetrievalStudy

        for backbone in args.backbone:
            study = RetrievalStudy(backbone, self.workspace(args), args.device, args.workers)
            for pool in args.pool:
                study.run(pool, args.method)


class ExportCommand(BaseCommand):
    """Save the debiased image encoder of a finished run."""

    name = "export"
    help = "save debiased weights as an OpenCLIP state dict"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        self.add_settings(parser)
        parser.add_argument(
            "--method", choices=[v.value for v in VARIANT], default=VARIANT.WEFIX.value
        )
        parser.add_argument(
            "--budget", type=int, help="components to remove; default: finished run"
        )

    @override
    def execute(self, args: argparse.Namespace) -> None:
        for run in self.pipelines(args):
            path = run.export(VARIANT(args.method), args.budget)
            log.info("wrote %s", path)


class FineTuneCommand(BaseCommand):
    """Train the LoRA adapters that induce the shortcut (CelebA, UrbanCars)."""

    name = "finetune"
    help = "fine-tune the biased models"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        self.add_settings(parser)

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .finetuning import BiasedFineTuner, FineTuningConfig

        workspace = self.workspace(args)
        tuner = BiasedFineTuner(FineTuningConfig(workers=args.workers), args.device)
        for name, backbone in product(args.benchmark, args.backbone):
            benchmark = load_benchmark(name, workspace.data)
            path = workspace.adapter(Setting(name, backbone))
            if not benchmark.fine_tuned or path.exists():
                log.info("%s %s: nothing to train", name, backbone)
                continue
            tuner.train(backbone, benchmark, path)


class DescribeCommand(BaseCommand):
    """Generate the class descriptions or the subclass names with an LLM."""

    name = "describe"
    help = "sample descriptions or subclass names from a language model"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        from .naming import NAME_REQUEST, PROMPT, GenerationConfig

        parser.add_argument("--benchmark", nargs="+", type=BENCHMARK, default=list(BENCHMARK))
        parser.add_argument("--prompt", type=PROMPT, default=PROMPT.SCENE, choices=list(PROMPT))
        parser.add_argument("--names", type=NAME_REQUEST, choices=list(NAME_REQUEST))
        parser.add_argument("--llm", default=GenerationConfig.model)
        parser.add_argument("--revision", default=None)
        parser.add_argument("--count", type=int, default=GenerationConfig.count)
        parser.add_argument("--tag", help="file name; default: the prompt's name")

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .naming import (
            ChatModel,
            DescriptionGenerator,
            GenerationConfig,
            SubclassNameGenerator,
        )

        default = GenerationConfig()
        revision = args.revision or (default.revision if args.llm == default.model else None)
        config = GenerationConfig(
            model=args.llm, revision=revision, prompt=args.prompt, count=args.count
        )
        model, workspace = ChatModel(config), self.workspace(args)
        for name in args.benchmark:
            benchmark = load_benchmark(name, workspace.data)
            if args.names:
                names = SubclassNameGenerator(model).generate(benchmark, args.names)
                names.save(workspace.subclass_names(name, args.tag or args.names.value))
                continue
            descriptions = DescriptionGenerator(model).generate(benchmark)
            descriptions.save(workspace.descriptions(name, args.tag or args.prompt.value), config)


class StudyCommand(BaseCommand):
    """Ablations and supplementary studies of WeFix."""

    name = "study"
    help = "run an ablation or supplementary study"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        from .studies import STUDIES, SharedBudgetStudy

        parser.add_argument("study", choices=[*STUDIES, SharedBudgetStudy.name])
        self.add_settings(parser)

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .studies import STUDIES, SharedBudgetStudy

        if args.study == SharedBudgetStudy.name:
            for backbone in args.backbone:
                SharedBudgetStudy().execute(backbone, self.workspace(args), args.device)
            return
        for run in self.pipelines(args):
            STUDIES[args.study]().execute(run)


class ExplainCommand(BaseCommand):
    """Selected words, component concepts, images along the direction, saliency."""

    name = "explain"
    help = "interpret what WeFix selected"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        from .analysis import ANALYSES

        parser.add_argument("analysis", choices=ANALYSES)
        self.add_settings(parser)

    @override
    def execute(self, args: argparse.Namespace) -> None:
        from .analysis import ANALYSES

        for run in self.pipelines(args):
            ANALYSES[args.analysis]().execute(run)


class ReportCommand(BaseCommand):
    """Average the saved results as in the paper's tables."""

    name = "report"
    help = "print result tables and compare them with the paper"

    @override
    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--csv", type=Path, help="also write one row per setting")
        parser.add_argument(
            "--compare", type=Path, metavar="CSV", help="list differences from these results"
        )

    @override
    def execute(self, args: argparse.Namespace) -> None:
        table = ResultTable.scan(args.results)
        lines = [*table.averages(), *RetrievalTable.lines(args.results)]
        if args.compare:
            lines += ["", *table.differences(ResultTable.read(args.compare))]
        sys.stdout.write("\n".join(lines).strip() + "\n")
        if args.csv:
            table.write(args.csv)


COMMANDS: tuple[type[BaseCommand], ...] = (
    RunCommand,
    BaselineCommand,
    RetrieveCommand,
    ExportCommand,
    FineTuneCommand,
    DescribeCommand,
    StudyCommand,
    ExplainCommand,
    ReportCommand,
)


def main() -> None:
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(prog="wefix", description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    defaults = Workspace()
    shared.add_argument("--data", type=Path, default=defaults.data)
    shared.add_argument("--artifacts", type=Path, default=defaults.artifacts)
    shared.add_argument("--results", type=Path, default=defaults.results)
    shared.add_argument("--device", default="cuda")
    shared.add_argument("--workers", type=int, default=8)
    subparsers = parser.add_subparsers(required=True)
    for command in COMMANDS:
        instance = command()
        subparser = subparsers.add_parser(
            instance.name, help=instance.help, description=command.__doc__, parents=[shared]
        )
        instance.configure(subparser)
        subparser.set_defaults(execute=instance.execute)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args.execute(args)
