# Chapter illustration style

Rules for the hero figure at the top of each `ss learn` chapter. The owner approved this style on 2026-12-13. The detail rules below come from his review on 2026-12-14. Follow every rule for new figures and when you touch old ones.

## The look

- **Flat, representative line art.** Draw recognizable objects that tell the chapter's idea before the caption does. Examples: record cards with an avatar and field icons, system stamps, a filing cabinet, a crosswalk ledger, a funnel, drawers, meters, a gauge, a machine with dials.
- **No people or characters.** Code-drawn figures looked "weird" and "not professional". If characters are ever wanted, they need an AI image API; ask first.
- **Not square.**
  - Use rounded shapes, and tilt cards 2–4° so they overlap like real paper.
  - Use curved connectors.
  - Give depth with a soft offset shadow.
  - Make one focal object larger than the rest.
- **One small story, read left to right:** before → process → after, or problem → idea.
- **Calm detail level.** It should look like a good technical-book spot illustration. Use a few well-chosen details, not many.

## Technical rules

- Inline `<svg>` right after the front matter, with `viewBox="0 0 600 300"` (height may vary).
- Add `role="img"`, a `<title>` and a `<desc>`, plus a one-line `<figcaption>`.
- Use only the shared `.h-*` classes from `web/src/styles/prose.css`. No inline colors or font sizes, so dark mode works.
- **Text:** at least 18 units, so it is at least 10 px at a 390 px phone width.
- **Size:** under 10 KB per figure.
- **Light shades, not primaries (owner, 2026-12-14).** The colorful parts use soft tints of the meaning colors, never the saturated UI primaries.
  - Fills (cards, open drawers, bars, gauge arcs, dots) use a pale tint.
  - Strokes use a soft mid shade, not the full primary.
  - Text on or in a colored element stays dark ink, or the darkest shade, for contrast. Never put light text on a light tint.
  - Dark mode uses muted, low-saturation versions of the same tints.
  - Use the hero tint tokens in `prose.css`; never reuse the widgets' `--link` / `--review` / `--new` / `--false-merge` primaries directly in a figure.
- **Meaning colors:** use them only for their meaning.
  - green = link
  - amber = review
  - blue = new
  - red = false merge / blocked
  - Use ink and grey tones for everything else.

## Detail rules (from the owner's review)

### Arrows and connectors

- **One arrowhead shape everywhere.** Use a small filled triangle, about 8×8 units, in the line's color.
  - Prefer an SVG `<marker>` with `orient="auto"` on `marker-end`, so the head always follows the line's direction.
  - Never use loose hand-drawn chevrons (`<`, `>`) as heads.
- **The head must point along the line.** Make the last 12+ units of the path straight and aimed at the target. A curve that bends right at the tip makes a crooked head.
- **Stop 4–6 units short of the target edge.** The head must not touch the shape, overlap it, stick out of it, or float far away from it.
- **Arrows enter an opening or face, not a slanted edge.** Example: into the mouth of a funnel, not along its side. When several lines enter one object, give them parallel or evenly fanned approach angles.
- **Merging lines need a clear junction.** Either:
  - join them at a visible junction dot and let one single line carry on to one arrowhead, or
  - give each line its own head at the target.
  
  Never put an arrowhead at a point where lines tangle together.
- **Dashed lines end on a solid segment** before the head, so the head never sits on a gap.
- **Blocked paths:** the line stops at the ✕ marker. Nothing continues past it: no arrow tip after it, and no stub touching the target. Keep the ✕ clear of other shapes by at least 6 units.

### Objects

- **Drawers and cabinets** must read as real furniture:
  - same front-view perspective and depth for every drawer;
  - each drawer front has a label slot and a pull handle;
  - an **open** drawer slides out: show its side walls, a thin floor line and 2–3 folder tabs inside;
  - highlight an open drawer with an outline color and a light fill on the drawer itself.
  
  Never draw a separate floating box. Never use a handle that reads as a UI glyph (a "−" or "+" button).
- **Avoid shapes that read as UI controls** (buttons, toggles, minus/plus signs) unless the object really is one.
- Keep stroke widths consistent: 2 units for outlines, 1.5 for details. Use the same corner radius family and the same shadow offset in every figure.

## Checking a figure (required)

1. Render each figure in light and dark at 600 px and 390 px. Headless Chrome works; see the overflow script in the sdd workspace.
2. **Zoom check:** crop every arrowhead, junction, ✕ and drawer at 3× and look at each crop. Fix any head that is crooked, detached, overlapping or not centered on its line.
3. The caption, the `<desc>` and the chapter text must agree with what is drawn. Every number must come from the data.
