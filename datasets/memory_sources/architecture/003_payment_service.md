# Payment Service — Architecture Specification

**Service ID:** SVC-003  
**Version:** 1.0  
**Owner:** Finance Team  
**Technology:** Python, FastAPI, PostgreSQL  
**Port:** 8003

## Responsibilities
- Payment authorization and capture.
- Refund processing.
- Transaction reconciliation.

## Business rules
- Transaction IDs use the `TXN-` prefix.
- Payment requests require an idempotency key.
- Failed transient payment requests may be retried up to three times.
- Refunds must not exceed the original captured amount.
- Duplicate payment requests return the original transaction result.

## Dependencies
- Order Service initiates payment and refund requests.
- Notification Service sends payment receipts.

## Restrictions
- Card information must never be stored.
- Monetary calculations must use Python Decimal.
- Permanent payment failures must not be retried.
