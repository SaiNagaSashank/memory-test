# Inventory Service — Architecture Specification

**Service ID:** SVC-004  
**Version:** 1.0  
**Owner:** Supply Chain Team  
**Technology:** Python, FastAPI, PostgreSQL, Redis  
**Port:** 8004

## Responsibilities
- Product stock management.
- Inventory reservation and release.
- Stock availability validation.

## Business rules
- Product identifiers use the `SKU-` prefix.
- Inventory reservations expire after 15 minutes.
- Available stock must never become negative.
- Failed payments trigger reservation release.
- Successful payments convert reservations into committed inventory.

## Dependencies
- Order Service initiates reservations.
- Redis manages distributed reservation locks.
- Notification Service sends low-stock alerts.

## Restrictions
- Stock updates must be atomic.
- Duplicate reservation requests must not reduce stock twice.
- Expired reservations must release their associated stock.
