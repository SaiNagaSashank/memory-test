# Notification Service — Architecture Specification

**Service ID:** SVC-006  
**Version:** 1.0  
**Owner:** Communications Team  
**Technology:** Python, FastAPI, RabbitMQ  
**Port:** 8006

## Responsibilities
- Email notifications.
- SMS notifications.
- Asynchronous event processing.

## Business rules
- Notification IDs use the `NTF-` prefix.
- Failed deliveries may be retried up to five times.
- Duplicate events must not produce duplicate notifications.
- Failed messages are moved to a dead-letter queue after retry exhaustion.

## Dependencies
- User Service publishes registration events.
- Order Service publishes order lifecycle events.
- Payment Service publishes transaction events.
- Inventory Service publishes low-stock events.
- Shipping Service publishes delivery updates.

## Restrictions
- Notification failures must not block order processing.
- Sensitive payment information must never appear in notifications.
