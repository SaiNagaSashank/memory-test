# Duplicate reservation decrement

Record ID: BUG-01
Project: NovaCart
Recorded at: 2026-03-01T12:00:00Z

Service: Inventory Service
Status: Resolved

Incident: A replayed reservation consumed stock twice.

Approved resolution: Return the unchanged stock when the reservation ID is already processed; for a new reservation reject nonpositive quantity or insufficient stock before subtracting.
