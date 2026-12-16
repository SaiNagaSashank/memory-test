# Incorrect refund calculation

Record ID: BUG-05
Project: NovaCart
Recorded at: 2026-03-05T12:00:00Z

Service: Payment Service
Status: Resolved

Incident: A refund exceeded the captured amount after prior refunds.

Approved resolution: Reject a nonpositive refund or negative captured/prior amount; reject if prior plus requested exceeds captured. Use Decimal.
