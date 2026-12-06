class CorpusError(ValueError):
    """A corpus file is malformed. The message names the file (and row), never a secret."""


class EmptySourceError(CorpusError):
    """A source listed nothing while the index holds its documents: refuse to delete them all.

    Jira answers a rejected token with 200 and zero issues, as if the project were empty.
    """
