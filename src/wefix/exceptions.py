"""Exceptions raised by WeFix."""


class WeFixError(Exception):
    """Base class of every error raised on purpose by this package."""


class MissingArtifactError(WeFixError, FileNotFoundError):
    """A stage needs a file that an earlier stage or the weights bundle provides."""


class DatasetNotFoundError(WeFixError, FileNotFoundError):
    """A benchmark's images or annotations are missing; see ``docs/DATA.md``."""


class UnsupportedModelError(WeFixError, TypeError):
    """The loaded model does not have the attention layout the edit requires."""


class ArtifactMismatchError(WeFixError, ValueError):
    """An artifact does not belong to the model or benchmark it is used with."""


class GenerationError(WeFixError, RuntimeError):
    """The language model did not return enough valid descriptions."""


class TrainingError(WeFixError, RuntimeError):
    """Fine-tuning diverged or changed the model where it must not."""
