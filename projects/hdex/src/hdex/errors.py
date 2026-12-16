"""H-DEX error types. Every error carries a stable code ``HDX-*``.

Codes in use (plan docs/plans/2026-12-13-hdex-core-phase1-M0-M3.md):
  HDX-GRP-001   atom selected by two explicit groups / bad selection
  HDX-CAP-001   unsupported force, setting or particle (barostat, CMAP, virtual site, ...)
  HDX-CAP-002   channel not available as an active channel yet (non-factorized ELEC cross block before Task 4)
  HDX-AUD-001   decomposition audit failed (term missing or counted twice)
  HDX-DOM-001   theta outside the feasible domain
  HDX-GRAPH-001 replica graph invalid (physical state missing / not connected / self loop)
  HDX-CKPT-001  checkpoint incompatible with the auxiliary system
"""


class HdexError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class GroupError(HdexError):
    pass


class CapabilityError(HdexError):
    pass


class AuditError(HdexError):
    pass


class DomainError(HdexError):
    pass


class GraphError(HdexError):
    pass


class CheckpointError(HdexError):
    pass
