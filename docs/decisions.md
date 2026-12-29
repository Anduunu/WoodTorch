# Design decisions

A short record of how WoodTorch is developing: what we decided, why, and what we
left out. Newest first.

## Everyday tools are listed once (2026-12-29)

- **Decision:** tools have an `everyday` setting. The tape measure, pencil, try
  square and ruler are listed at the front under "Keep these beside you", not on
  every step. Pictures still show them being used.
- **Why:** repeating them on most steps hid the tools worth fetching.
- **Left out:** hiding a tool because the previous step used it. People put the
  booklet down and come back, so each step still lists its main tools.

## Tool parameters must earn their place (2026-12-29)

- **Decision:** add a parameter only if it changes the geometry, the advice or the
  instructions. The tool holds what it is (kerf). The operation holds what you do
  (position and angle).
- **Why:** it keeps the API small and predictable.
- **Left out:** weight, price and teeth per inch. Also classes for types of tool,
  such as cutting or marking, until two tools share real code.

## Generic tools only (2026-12-29)

- **Decision:** WoodTorch includes general tools, not branded ones, for now.
- **Why:** instructions work with whatever the reader owns, and it avoids trademark
  and copyright questions about names, logos and CAD files.
- **Left out:** branded tools, until a company gives written permission.
