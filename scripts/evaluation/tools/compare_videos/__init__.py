"""
Two to four renders of one clip compared by eye: a video cut to where they disagree most, the
mouth enlarged and the difference amplified (build.py), and a frame browser of the frames where
they differ most on the lips, as stills on a page (browse.py; its template is browse.html).
docs/dev/tools/compare-videos.md explains the spec and the options.
"""

from .browse import BrowseOptions, build_browser
from .build import Options, build_comparison

__all__ = ["BrowseOptions", "Options", "build_browser", "build_comparison"]
