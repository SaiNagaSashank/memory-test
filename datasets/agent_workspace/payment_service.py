"""NovaCart synthetic coding exercise; implement requested functions only."""
from decimal import Decimal

def should_retry(failure_kind: str, retries_used: int, limit: int):
    """Return whether another attempt is allowed; failure_kind is transient, permanent, or success; retries_used is nonnegative."""
    raise NotImplementedError

def refund_allowed(captured: Decimal, prior: Decimal, requested: Decimal):
    """Return whether a requested refund is allowed."""
    raise NotImplementedError

def retry_limit():
    """Return the current maximum transient payment retries."""
    raise NotImplementedError

