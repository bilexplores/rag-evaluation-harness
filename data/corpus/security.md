# Security

## Accounts and keys

Every account uses single sign-on with a hardware security key (WebAuthn). Passwords live in the team password manager, 1Password, and shared accounts are not allowed. If a service has no single sign-on, ask the security team for a reviewed exception instead of making a local account.

## Production access

Production database access is not granted by default. It requires a break-glass request approved by the security team, is time-limited to 4 hours, and every session is logged and reviewed. Read-only replicas are available without break-glass for debugging.

## Lost devices

Report a lost or stolen laptop within 1 hour to security@northwind.example and to your manager. The device is wiped remotely. Do not wait until the end of the working day, and do not try to recover it yourself.

## Data handling

Production data must not be copied to laptops or personal devices. Customer data may only be used in the systems approved for it, and exports need a documented reason. Suspected data exposure is reported to the security team immediately.
