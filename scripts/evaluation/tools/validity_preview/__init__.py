"""
EX-21's changes, shown: every version of the held-out clip a validity run scored, beside the
clip, on one page a browser opens from the disk (build.py; the page's template is page.html).
docs/dev/tools/validity-preview.md explains the page and its checks.
"""

from .build import build_preview

__all__ = ["build_preview"]
