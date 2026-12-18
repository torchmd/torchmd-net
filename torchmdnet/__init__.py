import warnings
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("torchmd-net")
except PackageNotFoundError:
    # package is not installed
    pass

# FutureWarning is used instead of DeprecationWarning because Python hides
# DeprecationWarning by default unless it is raised from __main__.
warnings.warn(
    "torchmd-net is deprecated and no longer maintained. Development has moved "
    "to https://github.com/acellera/tensornet. Please migrate by installing it "
    "with `pip install acellera-tensornet`.",
    FutureWarning,
    stacklevel=2,
)
