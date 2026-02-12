"""Custom exception hierarchy for the protein segmentator."""


class SegmentatorError(Exception):
    """Base exception for all segmentator errors."""


class MissingInputError(SegmentatorError):
    """A required input file or resource was not found."""


class ConfigurationError(SegmentatorError):
    """Invalid or missing configuration."""


class CommandExecutionError(SegmentatorError):
    """An external command failed."""


class ManifestValidationError(SegmentatorError):
    """Dataset manifest validation failed."""
