# Shipping Service — Architecture Specification

**Service ID:** SVC-005  
**Version:** 1.0  
**Owner:** Logistics Team  
**Technology:** Python, FastAPI, PostgreSQL  
**Port:** 8005

## Responsibilities
- Shipment creation.
- Shipping charge calculation.
- Delivery tracking.

## Business rules
- Shipment IDs use the `SHP-` prefix.
- Standard shipping costs $5.
- Express shipping costs $15.
- VIP customers receive free standard shipping.
- Shipment creation requires successful payment confirmation.

## Dependencies
- Order Service provides confirmed order details.
- User Service provides delivery addresses and membership levels.
- Notification Service sends shipment status updates.

## Restrictions
- Unpaid orders must never be shipped.
- Duplicate shipment requests must not create multiple shipments.
