---
title: Orders
module: orders
version: "1.0"
updated_at: 2026-11-10
access: internal
owner: Order team
requirements:
  - id: REQ-ORD-001
    jira: [KAN-18]
    priority: high
---

# Orders

Reading an order and its status (`GET /orders/{orderId}` in `checkout-orders.yaml`).

## REQ-ORD-001: Order status API

`GET /orders/{orderId}` returns the order with its items, totals and status. The order
status is derived from the payment status and the shipment.

### Acceptance criteria

- The order statuses are `placed`, `paid`, `shipped`, `delivered` and `cancelled`.
- An order moves from `placed` to `paid` only when the payment status is `captured`.
- A shopper can only read their own orders; another shopper's order returns `403`.
- An unknown order returns `404`.
