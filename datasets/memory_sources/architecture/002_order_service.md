# Order Service — Architecture Specification

**Service ID:** SVC-002  
**Version:** 1.0  
**Owner:** Commerce Team  
**Technology:** Python, FastAPI, PostgreSQL  
**Port:** 8002

## Responsibilities
- Order creation and validation.
- Order lifecycle management.
- Order cancellation.
- Coordination between payment, inventory and shipping.

## Business rules
- Order IDs use the `ORD-` prefix.
- Inventory must be reserved before payment is initiated.
- Shipping begins only after successful payment.
- Orders cannot be cancelled after shipment.
- Failed payments must trigger inventory release.

## Dependencies
- User Service validates customer information.
- Inventory Service reserves product stock.
- Payment Service processes transactions.
- Shipping Service handles fulfillment.
- Notification Service sends order confirmations.

## Restrictions
- Order creation must be idempotent.
- Monetary calculations must use Python Decimal instead of float.
- An order cannot enter CONFIRMED status without successful payment.
