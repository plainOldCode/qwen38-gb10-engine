"""SM121 QSA metadata and reference helpers.

Optimized Triton code remains in the pinned vendor image until an independent
reference fixture and provenance entry are available.
"""

from .reference import QSAFixture, sparse_attention_reference, validate_qsa_metadata

__all__ = ["QSAFixture", "sparse_attention_reference", "validate_qsa_metadata"]
