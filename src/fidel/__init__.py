"""Fidel: search and question answering for Amharic."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fidel")
except PackageNotFoundError:  # run from source without installing (the bot image)
    __version__ = "0+source"
