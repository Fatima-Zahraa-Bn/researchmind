"""Project-wide exception hierarchy."""


class ResearchMindError(Exception):
    """Base class for all ResearchMind errors."""


class ConfigError(ResearchMindError):
    """Invalid or missing configuration."""


class LLMError(ResearchMindError):
    """The LLM provider failed or returned unusable output."""


class StructuredOutputError(LLMError):
    """The LLM output could not be validated against the expected schema."""


class ToolError(ResearchMindError):
    """An external tool (e.g. a literature API) failed."""


class BudgetExceededError(ResearchMindError):
    """A run exceeded its call, token or time budget."""
