# User Service — Architecture Specification

**Service ID:** SVC-001  
**Version:** 1.0  
**Owner:** Identity Team  
**Technology:** Python, FastAPI, PostgreSQL  
**Port:** 8001

## Responsibilities
- Customer registration and authentication.
- Customer profile management.
- Shipping address management.
- Customer membership classification.

## Business rules
- Customer IDs use the `USR-` prefix.
- Membership levels are STANDARD, PREMIUM and VIP.
- VIP customers are eligible for free standard shipping.
- Authentication tokens expire after 30 minutes.

## Dependencies
- Notification Service sends registration confirmation emails.
- Order Service validates customer identity through the User Service.
- Shipping Service retrieves customer delivery addresses.

## Restrictions
- Passwords must never appear in application logs.
- Customer IDs are immutable.
- Other services must not directly access the User Service database.
