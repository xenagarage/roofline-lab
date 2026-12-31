"""Errors the command line reports as one line on stderr with exit code 1."""


class RooflineError(Exception):
    """A problem the user can act on: bad input file, unreachable server, missing model."""
