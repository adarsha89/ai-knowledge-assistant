---
title: Shopping cart
module: cart
version: "1.1"
updated_at: 2026-11-14
access: internal
owner: Storefront team
requirements:
  - id: REQ-CART-001
    jira: [KAN-13]
    priority: high
  - id: REQ-CART-002
    jira: [KAN-14]
    priority: high
  - id: REQ-CART-003
    jira: [KAN-13, KAN-14]
    priority: medium
---

# Shopping cart

Adding and removing products, and the cart badge in the header. The storefront calls
`POST /cart/items` and `DELETE /cart/items/{productId}` (`storefront.yaml`).

## REQ-CART-001: Add a product to the cart

A shopper adds products to the cart from the product list, so they can buy several
products at once.

### Acceptance criteria

- Clicking "Add to cart" adds the product and changes the button to "Remove".
- The cart page lists each added product with its name, quantity and price.

## REQ-CART-002: Remove a product from the cart

A shopper removes a product from the product list or from the cart page.

### Acceptance criteria

- Clicking "Remove" removes the product and the button changes back to "Add to cart".
- The product no longer appears on the cart page.

## REQ-CART-003: Cart badge shows the number of items

The cart icon in the header shows a badge with the number of items in the cart.

### Acceptance criteria

- The badge shows the number of items in the cart.
- Adding a product increases the count by one; removing one decreases it by one.
- An empty cart shows no badge at all, not "0". Removing the last product hides the badge.
