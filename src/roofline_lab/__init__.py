"""roofline-lab: predict decode speed from memory bandwidth, then measure it."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("roofline-lab")
except PackageNotFoundError:  # running from a checkout through roofline.py, not installed
    __version__ = "0+unknown"
