"""
Comparison videos of two to four renders of one clip, cut to where they disagree most, the
mouth enlarged and the difference amplified (build.py). docs/dev/tools/compare-videos.md
explains the spec and the options.
"""

from .build import Options, build_comparison

__all__ = ["Options", "build_comparison"]
