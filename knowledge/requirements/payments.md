---
title: Payments
module: payments
version: "1.0"
updated_at: 2026-11-10
access: internal
owner: Payments team
requirements:
  - id: REQ-PAY-001
    jira: [KAN-19]
    priority: high
---

# Payments

The payment status API (`GET /payments/{paymentId}/status` in `payments-refunds.yaml`).
Payments are processed by the payment provider adapter (provider: PayFast, sandbox in
test).

## REQ-PAY-001: Payment status API

`GET /payments/{paymentId}/status` returns the status reported by the payment provider
adapter.

Consumers of this API: the checkout service (order confirmation), the order service
(order status), the refund service (refund eligibility) and the storefront confirmation
page. A change to this API affects all four.

### Acceptance criteria

- The statuses are `pending`, `authorized`, `captured`, `failed`, `refunded` and
  `partially_refunded`.
- The response includes `provider_reference` and `updated_at`.
- An unknown payment returns `404`.
