# Double notification on replay

Record ID: BUG-03
Project: NovaCart
Recorded at: 2026-03-03T12:00:00Z

Service: Notification Service
Status: Resolved

Incident: A repeated event generated two messages.

Approved resolution: If the event ID is already in the processed collection, do not send; otherwise send.
