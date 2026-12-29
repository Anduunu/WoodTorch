# Design decisions

A short record of how WoodTorch is developing: what we decided, why, and what we
left out. Newest first.

## Every bench is used (2026-12-29)

- **Decision:** a toolbox can have several benches, and each step uses the first that suits
  it. A second bench of the same height holds up the end of a long board, or shares wide
  and long work. Loose parts must rest on both benches or balance on one.
- **Why:** one bench can't hold a long board level, and people often own a pair.
- **Left out:** packing a lower bench up with scrap wood, and using more than two at once.

## Pictures are small in tests (2026-12-29)

- **Decision:** tests draw every picture at a quarter of its width and height.
- **Why:** drawing took most of the time. This runs the same code on far fewer pixels.
- **Left out:** skipping slow tests by default, because then they would be forgotten.

## The workshop is drawn from its tools (2026-12-29)

- **Decision:** `workshop_picture` lays out whatever tools it is given, at their real size.
  Each type of tool says where it is kept: on the wall, a worktop or the floor.
- **Why:** seeing your own workshop is a friendlier check than a list, and new machines
  will only need a CAD model and a place.
- **Left out:** arranging the tools yourself.

## Designs use only the tools in the workshop (2026-12-29)

- **Decision:** a toolbox can lack tools, and `missing_tools` compares it with what a
  project needs. The Studio still draws a design that needs something else, but says so and
  won't make its instructions. AIs are told to ask before adding a tool.
- **Why:** instructions are no use without the tools for them. Refusing the design outright
  would hide what it was missing.
- **Also:** tools are saved in the repo's `workshop` folder, apart from designs, because
  they stay the same from one design to the next. Git ignores it, because it is personal.
- **Left out:** kinds of tool that WoodTorch has no guide for, such as chisels.

## The Studio is a separate package (2026-12-29)

- **Decision:** the page for designing without code is `src/woodtorch_studio`. It uses
  `woodtorch`, which never imports it. Rooms, clashes and plans are in `woodtorch`.
- **Why:** people who write code don't need a page, and the page may later run online.
- **Left out:** a separate install, until the Studio needs its own dependencies.

## AIs join in through MCP (2026-12-29)

- **Decision:** the Studio is an MCP server, and its chat takes any `Assistant`. The page
  and AIs change a design through the same actions.
- **Why:** people can use the AI they already have, and nothing works for only one of them.
- **Left out:** a built-in AI provider, and signing in, until there is an online version.

## Wood is listed by its real size (2026-12-29)

- **Decision:** people list the wood they can buy. A name such as 1x2 is a label that
  fills in the usual US size, which they can correct.
- **Why:** planed wood is smaller than its name, and differs between countries.
- **Left out:** usual sizes for other countries, and counting how much someone has.

## The booklet opens with a plan (2026-12-29)

- **Decision:** the first screen shows the piece growing, one picture for each join,
  ending with the finished piece. Choosing a picture opens that stage's cuts and join.
  Shopping, tools and pieces are behind links.
- **Why:** a long list of steps didn't show how the build works. Showing every cut in
  the plan as well was too much to take in at once.
- **Left out:** side branches for parts built separately, such as a drawer, until a
  project needs them.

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
