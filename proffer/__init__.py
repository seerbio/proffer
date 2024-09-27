"""
proffer: Fast and flexible protein inference
"""

# Initialize the package.
try:
    from importlib.metadata import version, PackageNotFoundError

    try:
        __version__ = version("proffer")
    except PackageNotFoundError:
        pass

except ImportError:
    from pkg_resources import get_distribution, DistributionNotFound

    try:
        __version__ = get_distribution("proffer").version
    except DistributionNotFound:
        pass

# Here is where we can export public functions and classes.
from .infer import infer
