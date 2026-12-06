---
title: Checkout
module: checkout
version: "2.0"
updated_at: 2026-11-21
access: internal
owner: Checkout team
requirements:
  - id: REQ-CHK-001
    jira: [KAN-15]
    priority: high
  - id: REQ-CHK-002
    jira: [KAN-16]
    priority: high
  - id: REQ-CHK-003
    jira: [KAN-17]
    priority: high
---

# Checkout

The three checkout steps: information, overview and complete. Implemented by the
checkout service (`POST /checkout/quote`, `POST /checkout/orders` in
`checkout-orders.yaml`). The detailed rules are on the Confluence page
"Checkout and pricing rules".

## REQ-CHK-001: Checkout step 1, shopper information

The first step collects the shopper's first name, last name and postal code.

### Acceptance criteria

- First name, last name and postal code are required.
- Values are trimmed before the required check, so a value of only spaces counts as empty.
- Fields are checked in this order and only the first error is shown:
  "Error: First Name is required", "Error: Last Name is required",
  "Error: Postal Code is required".
- Continue opens the overview step; Cancel returns to the cart.

## REQ-CHK-002: Checkout step 2, order overview with tax and total

The overview shows the items, payment information, shipping information and the price
summary returned by `POST /checkout/quote`.

### Acceptance criteria

- Item total = the sum of price x quantity of all cart items.
- Tax = 8% of the item total, rounded half up to 2 decimals. Tax is calculated once on
  the item total, not per item.
- Total = item total + tax. Example: 2 x $15.99 gives item total $31.98, tax $2.56,
  total $34.54.
- The overview shows the same items, quantities and prices as the cart.
- Finish places the order; Cancel returns to the product list.

## REQ-CHK-003: Checkout step 3, complete the order

Finish calls `POST /checkout/orders`. The checkout service creates the order with status
`placed`, authorises and captures the payment, then polls
`GET /payments/{paymentId}/status` until the status is `captured` or `failed`.

### Acceptance criteria

- When the payment is captured, the page shows "Thank you for your order!".
- The cart is emptied and the cart badge disappears.
- Back Home returns to the product list.
- When the payment fails, or is not captured within 30 seconds, the shopper stays on the
  overview with "Payment failed, please try again" and the cart is kept.
