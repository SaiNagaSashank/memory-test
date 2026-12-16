# Retrying permanent declines

Record ID: BUG-02
Project: NovaCart
Recorded at: 2026-03-02T12:00:00Z

Service: Payment Service
Status: Resolved

Incident: Permanent declines were retried.

Approved resolution: Retry only a transient failure, and only while the number of retries already used is below the configured limit. Never retry permanent failures or success.
