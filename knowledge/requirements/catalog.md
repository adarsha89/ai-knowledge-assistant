---
title: Product catalogue
module: catalog
version: "1.1"
updated_at: 2026-11-12
access: public
owner: Storefront team
requirements:
  - id: REQ-CAT-001
    jira: [KAN-11]
    priority: high
  - id: REQ-CAT-002
    jira: [KAN-12]
    priority: medium
---

# Product catalogue

What shoppers see on the product list page after login. Data comes from
`GET /products` (`storefront.yaml`).

## REQ-CAT-001: Show the product list after login

The product list page shows every active product returned by `GET /products`.

### Acceptance criteria

- Each product shows its name, description, image, price and an "Add to cart" button.
- Prices are shown in USD with two decimals, for example `$29.99`.
- Only logged-in shoppers can open the page; others are sent to the login page.

## REQ-CAT-002: Sort products by name or price

Shoppers sort the product list with a dropdown. The API supports the same four options
with `GET /products?sort=`.

### Acceptance criteria

- The options are Name (A to Z), Name (Z to A), Price (low to high) and
  Price (high to low).
- The default order is Name (A to Z).
- Products with the same price keep name order (A to Z) as a tie-breaker.
