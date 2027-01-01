# Design decisions

A short record of how WoodTorch is developing: what we decided, why, and what we
left out. Newest first.

## Every booklet has the same disclaimer (2027-01-01)

- **Decision:** a short warning is above the plan, on the opening screen and the first printed page. It replaces a shorter one that was only
  about strength and was below the plan, where a phone or a big design hid it. The words are in `instructions/_disclaimer.py`, for booklets made from Python and from the Studio.
- **Why:** anyone can now make a booklet, and nobody may have built that design before. People should know that before they pick up a saw.
- **Left out:** a box to tick first, because people tick those without reading, and repeating it on every step.

## One maintainer, and issues before code (2027-01-01)

- **Decision:** anyone can open an issue, but only people who are invited are asked for pull requests, for now. Security problems are reported
  privately, and only the newest release gets fixes.
- **Why:** one person looks after WoodTorch, and checking code takes longer than writing it.
- **Tests on GitHub:** they run on pull requests and on `main`, with no secrets and only permission to read. Actions are pinned to exact
  commits, because a tag can be moved to different code.
- **Left out:** tests on Windows and macOS, a code of conduct, and releasing to PyPI from GitHub.

## Whole designs live in packages of their own (2027-01-01)

- **Decision:** WoodTorch has no designs made to measure. `find_designs` finds them in other packages, through the entry point group
  "woodtorch.designs", and the Studio lists whatever it finds.
- **Why:** WoodTorch is open source, and someone may want to sell plans for a design. Anything in this repo is given away, so a design for
  sale can't be in it, even for a while.
- **What stays here:** whatever another design could use, such as jobs, cutting lists, `Frame` and `Fixing`. The tests use a slatted stand, from the examples.
- **When a design changes:** `renew_plan` drops sizes that it no longer has and numbers that it no longer allows, so that saved work still opens.
- **Left out:** designs in this repo that are hidden by `.gitignore`, because one mistake would publish them, and loading them from a folder of Python files,
  because a file from a stranger could run anything.

## Designs are made to measure in the room (2027-01-01)

- **Decision:** a `Design` lists its `choices`: sizes, numbers of things and woods. `work_out` gives their limits in about a millisecond, without
  building anything. The Studio makes its controls from those, so no design needs a page of its own.
- **On the page:** "Load design" has a "Made to measure" section. The design stands in the room straight away, and you type a size or drag a red dot, as
  for a box. Lists offer only what works, and wood from the person's workshop comes first. A form with a preview was the other way, but it
  couldn't show whether the thing fits beside an alcove or a cupboard.
- **One change at a time:** `resize` keeps the rest of the design as big as it was. A number that no longer fits is worked out again.
- **Limits:** a design refuses only what can't be made. What is only worth knowing is a note ("Good to know").
- **Left out:** fitting a design to an alcove with one button.

## Steps say what must result, and tools decide how (2027-01-01)

- **Decision:** a `Job` says what must result, such as a notch or a 6 mm hole. Its `techniques` are the ways to do that,
  best first, and the first that the reader's `Kit` can do is used. A `Task` is a step made of jobs, which `Project.do` records.
- **Why:** instructions often mix what has to be made with how one set of tools makes it. Now someone with a
  mitre saw or a chisel is told to use it, no size ever changes, and a missing tool is named with the steps that need it.
- **Beside cuts and joins:** `Project.cut` and `join` stay as they are, because they work out their own steps. Tasks are for a build whose
  order and words matter more, such as trying one piece before cutting the rest.
- **Left out:** tasks in plans, and moving the older guides over to jobs. A notch has one way, and [half-laps.md](half-laps.md) has the others.

## A whole design can be a function of a few sizes (2027-01-01)

- **Decision:** a design may be worked out in Python, and a plan may name it instead of listing parts. It is saved, loaded and resized like any other plan.
- **Why:** in some designs the screws, the number of parts and the cutting list depend on each other in ways that a plan's formulas can't say.

## A saved design is only a plan (2027-01-01)

- **Decision:** "Load design" in the Studio shows pictures of example and personal designs, so that nobody has to start from
  scratch. "Save design" adds to the personal ones, or downloads a file. Each is a plan, as JSON, which `plan_text` and `read_plan` write
  and read in Python. It has no tools, room or position, so it is made with the workshop of whoever opens it.
- **Folders:** examples are shipped in `example_designs`. Personal designs are saved in `personal_designs`, beside the person's work
  and outside the repo, so that they are never published by accident.
- **Why:** the plan already holds the whole design, with sizes that can be changed. Python functions would do too, but
  opening one from a stranger could run anything.
- **Also:** older work saved by the Studio, such as a backup of `workspace.json`, can be opened with "From a file". Only its design is used.
- **Left out:** letting AIs load designs, saving a `Project` that was written in Python, and a version number
  in the file, until the plan's fields change.

## L-shaped boards are a board with laps (2027-01-01)

- **Decision:** a `Board` keeps its five numbers, and `laps` lists the blocks missing from its ends. A `Cut` with a `depth`
  leaves a slot, and the block falls off where two slots meet. The cuts must meet exactly, or they are refused.
  Faces beside a lap are in two parts, so every face still has four sides.
- **Why:** most boards are plain, and nothing changes for them. For a short time, `cut_lap` removed the block in one
  go, because every way of cutting one leaves the same shape. But no tool did it, so it skipped the saw's limits, its kerf
  and the real steps, which instructions need. Other ways to cut one are in [half-laps.md](half-laps.md).
- **One kind of cut:** stopping part way is not another operation, only a `Cut` with a `depth`. Everything that
  takes a `Cut`, such as `advice`, `rank_saws` and `find_hold`, then needs nothing extra.
- **Holding:** for the cheek, a board stands in a folding bench's jaws, which is an exception to holding wood in two
  places. It is refused if over 4 times its thickness sticks out, because it would wobble. That and the 10 mm gap above
  the jaws are our guesses.
- **Glue:** every pair of faces that touches is glued, with a `Joint` for each. The best pair decides the rating, so a
  half-lap's end-grain shoulders don't make its cheeks look weak.
- **Left out:** chisels, which finish a lap without changing its shape and come later, laps in the middle of a board or in a sloping end, sawing through a board that has laps, how big each
  glued face is, and anything in projects, instructions or the Studio, which refuse laps.

## Saws are ranked by how convenient they are (2026-12-31)

- **Decision:** each saw scores each direction of cut in `convenience`: 3 for what it is made for, 2 for what it does well
  and 1 for what another saw would do more easily. `rank_saws` orders saws by their advice first, then by this score, then
  by the order given. `Project.cut` takes one saw or several.
- **Why:** two saws can both suit a cut, but one is easier. A band saw is best along a board, and a tenon saw is easier
  across a long one, which is awkward to slide sideways. Scores on each saw mean that a new one, such as a mitre
  saw, needs no changes elsewhere. `Saw` refuses a class without them, so none can be forgotten.
- **Left out:** ranking by the size of the wood or how many pieces there are, and choosing between saws in the Studio. That
  needs instructions for the band saw first.

## Wood is held in two places for every cut (2026-12-31)

- **Decision:** `holding` finds a bench and two places to hold the wood, on the same side of the line and clear of the
  saw. The same answer is used to refuse a cut, to say which clamps are missing and to draw the instructions. Two pegs
  in a folding workbench's jaws count as both places, and a table needs two clamps.
- **Why:** one place lets the wood turn. Before this, a project accepted a 45 mm board cut at 40, and drew it on a table
  with no clamps. A cut right through from an end is refused by the same rule, because nothing is left to hold.
- **What changes:** the longer side of each cut must be at least 85 mm with F-clamps, or 189 mm in the jaws. Someone with
  a table and one clamp is now asked for a second.
- **Left out:** tools that the wood is moved through, such as the band saw, which need other checks. Instructions
  refuse them for now. Also standing a board up for a cut that stops.

## Each saw says which cuts it suits (2026-12-31)

- **Decision:** `TenonSaw.advice` rates a cut good, hard or impossible. `max_depth`, 70 mm, is the blade below its stiff
  back, and deeper cuts are refused. `max_along_grain`, half the blade's length, is a rule of thumb, and longer cuts are
  only called hard. Cuts across the grain have no greatest distance.
- **Why:** the same cut can be easy with one saw and hopeless with another. One limit would either refuse slow cuts or
  allow ones that can't be made. This also means that wood over 70 mm thick is now refused.
- **Left out:** other saws. A bandsaw or table saw will be a class of its own, because how it is used, held and kept safe
  differs too, and shares the `Saw` base class. Also choosing between saws, sawing from both sides, and
  entering these sizes in the Studio.

## One kind of cut, described by faces (2026-12-31)

- **Decision:** a `Cut` names the face that the saw goes into and the face to measure from. It can go across a board,
  along it or through its thickness. `saw.cut(board, at=350)` still works. The faces are recorded with the cut.
- **Why:** half-laps need two directions of cut. Names of faces are easier to get right than turning the board
  or giving a plane, and one description covers every direction.
- **Left out:** cuts that stop partway, which come next, and tilted cuts, which are hard to do by hand. Also
  instructions for the new directions, so a `Project` refuses them for now.

## Saws share a base class, and there is a band saw (2026-12-31)

- **Decision:** `Saw` has the kerf and works out the cut. `TenonSaw` and `BandSaw` inherit from it. A band saw
  always has a fence and always uses it, so it refuses cuts that aren't parallel to a side of the board, or are
  further from it than the fence reaches. The Studio draws it in the workshop, but never chooses it for a design.
- **Why:** two saws now share real code. With a band saw the wood moves and the blade doesn't, so the steps for
  a hand saw would be wrong and unsafe. Assuming a fence keeps cuts
  straight and pieces the same length, without asking what each person has.
- **Left out:** a guide for band saws, choosing a saw for each cut, and cutting without a fence, such as curves.

## One class or function in each file (2026-12-31)

- **Decision:** each old module, such as `tools.py`, is now a folder with one class or function in each
  file. Classes that share a base class have a folder with the base class in it. Code outside still imports
  from the top folder, such as `woodtorch.tools`. The rules are in `AGENTS.md`.
- **Why:** it is easier to see what exists and where to add to it. Only the layout and imports changed.
- **Left out:** splitting up big classes, such as `Workspace`, which would change how they work. Also base
  classes for tools that share no code, such as saws, and splitting up tests, examples and scripts.

## WoodTorch and the Studio are one install (2026-12-31)

- **Decision:** `woodtorch` on PyPI includes `woodtorch_studio`. They stay separate in the code.
- **Why:** the Studio needs nothing extra and is small. It uses the insides of `woodtorch`, so
  the two must always be the same version. Beginners have one thing to install.
- **Left out:** a `woodtorch-studio` package, until the Studio needs its own dependencies, such
  as for the online version.

## NumPy is a dependency (2026-12-31)

- **Decision:** installing WoodTorch installs NumPy, though our code doesn't use it.
- **Why:** without it, PyTorch shows a warning that looks as if WoodTorch is broken.
- **Left out:** hiding the warning, which could hide a real problem.

## Someone can use only what they have (2026-12-29)

- **Decision:** a tick box, which AIs can also set, refuses an AI's design if it needs wood or screws that the
  person doesn't have, or more than they have. Cards about missing wood wait while there are sketches.
- **Why:** someone asked for this in the chat, but the page kept asking about wood for the old design.
  Nothing but the AI's memory made it keep its promise.
- **Left out:** refusing sizes that the person changes by hand. They only get advice.

## The Studio stands things on other things (2026-12-29)

- **Decision:** `on` takes the name of a shape, and the Studio puts the sketch or design in the middle
  of its top. Sketching also says which part of the room the sketch fills.
- **Why:** an AI put a small stand 34 cm in front of the table it was for, then said that it was centred.
- **Left out:** standing things anywhere but the middle, which can still be done with numbers.

## Designing is quicker (2026-12-29)

- **Decision:** boards remember their corners and faces, unless gradients are needed. A refused plan is
  kept as a draft that `edit_design` can fix, and all of its problems are reported at once. Claude Code
  is started before it is needed, and PyTorch is warmed up once the page is open.
- **Why:** in one test, a bookcase took 36 seconds from choosing its sketch to seeing the design, 12 of
  them in the Studio. It now takes 21, with less than 1 in the Studio. The rest is the AI.
- **Left out, because tests showed no gain:** Haiku or Opus for designs, turning off the AI's thinking,
  fewer PyTorch threads, and letting the Studio choose where screws go.

## Clamps are counted, and steps use no more than there are (2026-12-29)

- **Decision:** each kind of clamp has a `count`. Two joints glued together use two alike, or one each of
  two kinds. With one clamp, it holds the first joint until a screw does, then moves to the next. If that
  can't work, as with glue alone, `missing_tools` asks for another. A table holds wood with one or two.
- **Why:** a booklet that needs more clamps than someone has can't be followed. Work saved before this
  counts as two, because that is what booklets assumed.
- **Left out:** counting other tools, more than two clamps at once, holding wood on a table with two
  different kinds, and drawing each clamp in the workshop.

## Wood and screws have cards (2026-12-29)

- **Decision:** "+ Wood" and "+ Screws" open boxes like the one for tools. What someone has or will buy
  comes first, with its amount and how many the design uses. Common sizes to add come after.
- **Why:** it is one way to choose everything, and shows what is left to buy at a glance.
- **Left out:** correcting a size after adding it. Take it out and add it again.

## Tools are chosen from cards in sections (2026-12-29)

- **Decision:** "+ Tools" opens every tool as a picture, grouped into sections such as Clamps.
  Choosing one adds it, and choosing it again takes it out. It replaces a drop-down list and a
  separate list of tools you could add.
- **Why:** beginners recognise a picture before a name, and sections leave room for more tools.
- **Left out:** searching.

## People may have several kinds of clamp (2026-12-29)

- **Decision:** a quick-release clamp joins the F-clamp, in 300 mm and 450 mm sizes. Each join uses the
  first clamp in the toolbox that reaches. `join` only refuses glue if no usual clamp could reach. If
  one could but isn't in the toolbox, the design is drawn and `missing_tools` asks for it.
- **Why:** thick joints need a wider clamp, and taking a tool out of a workshop shouldn't break a design.
  Both sizes share one model with a stretched bar. It is a general design, not a copy of a brand's.
- **Left out:** using a quick-release clamp to push things apart.

## The workshop is one place for everything you have (2026-12-29)

- **Decision:** wood and screws moved into the Workshop tab, beside the tools, and it is now a live 3D
  room that people arrange by dragging. Tools snap to the walls, small things to a worktop and
  benches to the floor. Wood leans on a wall, and screws are in boxes.
- **Why:** it is one place to look, and making your own workshop is fun. Snapping keeps it
  looking right without any skill. This replaces the drawn picture of the workshop.
- **Left out:** more than one corner, furniture, and stopping people from putting things in the way.

## Wood and screws have an amount (2026-12-29)

- **Decision:** each size says how many someone has. 0 means that they can buy it, and it is
  drawn dotted. Instructions list what to take from the workshop apart from what to buy.
- **Why:** people want to use up what they have, and to know what is left to get.
- **Left out:** taking away what was used once something is built, and wood that is longer than the
  design needs. Boards still have to match in size.

## The page asks before adding to the workshop (2026-12-29)

- **Decision:** a card asks about anything a design needs that isn't there. It is worked out from the
  design, not sent by the AI. Saying no is remembered with the design, and tells the helper to change it.
- **Why:** an AI can forget to ask, or add things that someone doesn't have.
- **Left out:** asking about everything at once. One at a time is calmer.

## Glued joints must be clamped (2026-12-29)

- **Decision:** `join` refuses glue where a clamp can't reach. The booklet has a "Clamp" step
  after pressing. Clamps come off once screws hold the joint. A screw under a clamp goes in
  last, and if there is no room to drill at all, the glue must set first.
- **Why:** parts slide on wet glue as soon as you drill. Marking now comes before gluing, so
  that there is less to do while it is wet.
- **Left out:** clamps of other sizes (since added), clamping at an angle, and scrap wood to spread the load.

## Lettering is Comic Mono (2026-12-29)

- **Decision:** Comic Mono replaces the handwriting font, Caveat, in the booklet and the Studio.
- **Why:** the pictures already look like pencil, and joined-up writing on top was too much.
  Its digits are also clear enough to use for measurements.

## Matching work is done together (2026-12-29)

- **Decision:** steps still come just before they are needed, but matching pieces are cut all
  at once, from as many boards as it takes. `project.repeated` does the same for joins. The
  booklet explains a loop once, then says how the others differ.
- **Why:** a unit with five shelves took 23 steps, and its plan was too much to take in. With
  loops it takes 5, and needs fewer boards.
- **Also:** the loops are in the design, and the booklet only follows them. AIs get a tip when
  matching pieces are cut separately.
- **Left out:** uneven spacing, a repeat inside a repeat, and spotting matching joins that were
  written out one by one.

## AIs must sketch before they design (2026-12-29)

- **Decision:** an AI can only make or change a design from a sketch that the person chose.
  `do_for_ai` refuses otherwise, except to fix a design that still has problems. Changes are
  sketched over the design. People can still edit sizes by hand.
- **Why:** when it was only advice, AIs skipped it for clear requests, and small changes went
  wrong with nothing to agree on first.
- **Left out:** sketching changes to the room or the wood list, which are quick to undo.

## The Studio places things in alcoves (2026-12-29)

- **Decision:** `inside` takes the name of a space, and the Studio works out the position.
- **Why:** an AI measured from the wrong corner, hit the wall, and moved the shelves out in
  front of the alcove.
- **Left out:** resizing a design to fit. It is refused with the size it must be under.

## The chat runs Claude Code (2026-12-29)

- **Decision:** if Claude Code is installed, the chat runs it in the background with only the
  Studio's tools. Haiku sketches, and Sonnet makes and changes designs. This
  replaces having no AI provider built in.
- **Why:** beginners shouldn't need a terminal. In one test of each, three sketches took about
  10 seconds. Haiku's full design was quicker (34 seconds, not 47) but had weak joints.
- **Left out:** API keys, other providers, and choosing the model on the page.

## Rough sketches come before designs (2026-12-29)

- **Decision:** an AI can send a few ideas as plain boxes and lines, which the page draws
  stroke by stroke. The person chooses one, and only then is it designed. Sketches aren't
  checked for clashes, joints or strength.
- **Why:** most of the wait is the AI writing a full plan. A sketch is far shorter, and
  choosing first avoids designing the wrong thing.
- **Left out:** sending each stroke as it is thought of, because every call to a tool adds
  a wait.

## Designs can be changed a piece at a time (2026-12-29)

- **Decision:** `edit_design` changes, adds or removes named entries, using `edit_plan`.
- **Why:** sending the whole plan again to fix one joint was slow.
- **Left out:** choosing the model for other AI apps, because over MCP that is up to the app.

## The page opens before PyTorch loads (2026-12-29)

- **Decision:** the server starts first and loads the slow packages in the background,
  while the page shows each step. Other requests wait until it is done.
- **Why:** loading took from 13 to 39 seconds when tested, with nothing to see.
- **Left out:** a progress bar, because Python can't tell how far through a package it is.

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
- **Left out:** arranging the tools yourself (since added).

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
- **Left out:** a built-in AI provider (since added), and signing in, until there is an online version.

## Wood is listed by its real size (2026-12-29)

- **Decision:** people list the wood they can buy. A name such as 1x2 is a label that
  fills in the usual US size, which they can correct.
- **Why:** planed wood is smaller than its name, and differs between countries.
- **Left out:** usual sizes for other countries, and counting how much someone has (since added).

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
