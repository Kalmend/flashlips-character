"""
SyncNet lip-sync scores (LSE-C, LSE-D): a port of joonson/syncnet_python (MIT, Copyright
(c) 2016-present Joon Son Chung; the licence is in LICENSE in this folder).
"""

from .scorer import SyncNetScorer, SyncScore, confidence_from_features

__all__ = ["SyncNetScorer", "SyncScore", "confidence_from_features"]
