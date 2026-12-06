---
title: Refunds
module: refunds
version: "2.0"
updated_at: 2026-11-20
access: internal
owner: Payments team
requirements:
  - id: REQ-REF-001
    jira: [KAN-20]
    priority: high
  - id: REQ-REF-002
    jira: [KAN-21]
    priority: medium
---

# Refunds

Requesting and tracking refunds (`POST /refunds`, `GET /refunds/{refundId}` in
`payments-refunds.yaml`). Implements the Confluence page "Refund rules v2".

## REQ-REF-001: Request a refund within 30 days of delivery

`POST /refunds` creates a refund request for a delivered order.

### Acceptance criteria

- A refund can be requested up to and including day 30 after the delivery date. Day 1 is
  the day after delivery, and dates are compared in UTC.
- Only delivered orders whose payment is captured (or partially refunded) can be refunded.
- A request on day 31 or later returns `422` with error code `REFUND_WINDOW_EXPIRED`.
- The total refunded amount can never exceed the captured amount.
- Only the shopper who placed the order, or a support agent, can request a refund;
  anyone else gets `403`.

## REQ-REF-002: Refund status API

`GET /refunds/{refundId}` returns the refund status, so that support and shoppers can
track it.

### Acceptance criteria

- The statuses are `requested`, `approved`, `rejected`, `processing` and `completed`.
- A rejected refund always includes a `rejection_reason`.
- A shopper can only read refunds for their own orders.
