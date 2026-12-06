---
title: Authentication and user profiles
module: auth
version: "1.2"
updated_at: 2026-11-18
access: internal
owner: Identity team
requirements:
  - id: REQ-AUTH-001
    jira: [KAN-7]
    priority: high
  - id: REQ-AUTH-002
    jira: [KAN-8]
    priority: high
  - id: REQ-AUTH-003
    jira: [KAN-9]
    priority: high
  - id: REQ-AUTH-004
    jira: [KAN-10]
    priority: medium
  - id: REQ-USR-001
    jira: [KAN-22]
    priority: medium
---

# Authentication and user profiles

How shoppers sign in to and out of the ShopFlow storefront, and how back-office tools
manage user profiles. The storefront calls the auth endpoints of the storefront API
(`storefront.yaml`).

## REQ-AUTH-001: Log in with valid credentials

A shopper logs in with a username and password. The storefront calls `POST /auth/login`
and keeps the returned session token for the browser session only (it is not stored
after the browser closes).

### Acceptance criteria

- Given a valid username and password, when the shopper clicks Login, then the product
  list page (`/inventory.html`) is shown.
- The product list is visible right after login.
- The session token is kept for the browser session only.

## REQ-AUTH-002: Show an error for a wrong username or password

When the username and password don't match a user, the login fails with one generic
message, so an attacker can't tell whether the username exists.

### Acceptance criteria

- Given a known username and a wrong password, the error
  "Epic sadface: Username and password do not match any user in this service" is shown.
- The same message is shown for an unknown username.
- The shopper stays on the login page.

## REQ-AUTH-003: Block locked-out users from logging in

Support can lock an account (for example after fraud or chargebacks). A locked account
can't log in, even with the correct password.

### Acceptance criteria

- Given a locked account and the correct password, the error
  "Epic sadface: Sorry, this user has been locked out." is shown.
- The shopper stays on the login page.
- `POST /auth/login` returns `423` with error code `ACCOUNT_LOCKED`.

## REQ-AUTH-004: Log out from the side menu

A shopper can log out, so that nobody else can use the session on a shared device.

### Acceptance criteria

- The side menu has a Logout item.
- After logout the login page is shown and the session token is invalidated
  (`POST /auth/logout` returns `204`).
- Opening `/inventory.html` after logout redirects to the login page.

## REQ-USR-001: User profile API

Back-office tools manage users with `POST /users` and `GET /users/{id}`. Both endpoints
need a bearer token from `POST /auth/login`.

### Acceptance criteria

- A user has an `id`, a `name` and an `email`.
- `POST /users` returns `201` with the created user.
- `POST /users` with an email that is already registered returns `409`.
- `GET /users/{id}` for an unknown id returns `404`.
