---
name: Trackside Labs
description: "The new public site: a petrol timing screen, chalk text, one pink car, tyre colours only on tyres."
colors:
  petrol: "#0c2b31"
  band: "#143c44"
  hairline: "#2c565d"
  rule: "#5f8f93"
  line: "#7fb0b3"
  muted: "#9dbab6"
  chalk: "#e4eeea"
  pink: "#ff7ab0"
  tyre-soft: "#ff5a50"
  tyre-medium: "#ffd23c"
  tyre-hard: "#f4f7f6"
  tyre-intermediate: "#3fcf74"
  tyre-wet: "#56a5ff"
typography:
  display:
    fontFamily: "'Sofia Sans Extra Condensed', sans-serif"
    fontSize: "clamp(50px, 6vw, 88px)"
    fontWeight: 800
    lineHeight: 0.92
    letterSpacing: "-0.01em"
  headline:
    fontFamily: "'Sofia Sans Extra Condensed', sans-serif"
    fontSize: "36px"
    fontWeight: 700
    lineHeight: 1
  row:
    fontFamily: "'Sofia Sans Extra Condensed', sans-serif"
    fontSize: "21px"
    fontWeight: 500
    lineHeight: 1
  number:
    fontFamily: "'Sofia Sans Extra Condensed', sans-serif"
    fontSize: "19px"
    fontWeight: 500
    lineHeight: 1
  body:
    fontFamily: "'Sofia Sans', sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.5
spacing:
  page: "clamp(16px, 3.4vw, 56px)"
  section: "64px"
  section-phone: "52px"
---

# Design system: Trackside Labs

This is the look of the new public site, approved by Tomasz on 2026-12-24. The Streamlit app keeps its old orange and graphite look until the new site replaces it; its rules are in this file's git history.

Reference pages are in `design/mocks/`, the ones starting with `g-`. If a mock and this file disagree, this file wins.

## Idea

A timing screen that explains the race. One line falls away from the winner, and one car is in colour. The numbers do the talking.

It is not a betting site, a dashboard template or official F1 branding. No carbon fibre, checkered flags, team liveries or speed effects.

## Colours

| Name | Hex | Use |
|---|---|---|
| Petrol | `#0c2b31` | Page background |
| Band | `#143c44` | Highlighted row, safety car laps |
| Hairline | `#2c565d` | Borders between rows and sections |
| Rule | `#5f8f93` | Zero lines, connecting lines, dots |
| Line | `#7fb0b3` | Other cars on a chart, bars |
| Muted | `#9dbab6` | Notes, axis labels, table headings |
| Chalk | `#e4eeea` | Text, the winner's line, medians |
| Pink | `#ff7ab0` | The one car or fact the page is about |

- Pink marks one subject per page. It is never decoration, a button fill or a second series. The focus outline is the only other use.
- One theme at launch. There is no light version.

### Tyres

| Tyre | Hex | Letter |
|---|---|---|
| Soft | `#ff5a50` | S |
| Medium | `#ffd23c` | M |
| Hard | `#f4f7f6` | H |
| Intermediate | `#3fcf74` | I |
| Wet | `#56a5ff` | W |

These are the colours used during a race. They appear on tyres and nowhere else. Each carries its letter in petrol, so nobody has to tell them apart by colour. A stint too short for its letter shows colour only and needs a text label for screen readers.

## Type

Sofia Sans for sentences. Sofia Sans Extra Condensed for headings, table rows and every number.

| Level | Size and weight | Use |
|---|---|---|
| Display | 50 to 88 px, 800 | One finding per page |
| Headline | 36 px, 700 | Section headings |
| Row | 21 px, 500; names 700 | Table rows; 22 to 24 px in the gap table |
| Number | 19 px, 500, tabular figures | Values, axis labels |
| Body | 17 px, 400; lead 18 px, notes 16 px | Text, at most 62 characters wide |

## Layout

- Full width, with page padding of 16 to 56 px. Sections sit 64 px apart, 52 px on a phone.
- Flat: hairlines, no shadows, no cards, no rounded panels.
- Two columns above 820 px, one below.
- Every page opens with the finding as a headline, a lead of one to three sentences, then the main chart.
- No sideways scrolling from 320 to 1440 px.

## Charts and tables

**Gap chart.** The main chart. Seconds to the winner on every lap: winner flat in chalk, the followed car in pink, two rivals in Line. Ahead is up. Safety car laps are bands. Each pit stop is a dot in the colour of the new tyre. Names and final gaps sit at the line ends, with no separate legend for cars.

**Gap table: "Where every second went".** Sits right under the gap chart on home and on the race page. All cars, with start, position after lap 1, opening lap, stops and safety cars, racing laps, gap and tyres by lap. Each part is a number plus a bar, and all bars in a table share one scale.

- Lapped cars show "+1 lap", retired cars "Out, lap 23", non-starters "Did not start", as in the official result.
- If the official result adds time to a car, a note says so.
- On a phone each car becomes a small block. Home shows eight, with a button for the rest. The race page shows all.

**Forecast against result.** Two ordered lists joined by lines, the followed car in pink. Misses are as visible as hits.

**Team pace.** One dot per race. From race 5, a bar for the median and a line for its 95% range.

**Adding up a gap.** Bars that each start where the last one ended, finishing on the total.

Every chart and table keeps to these:

- Say what the unit is and which direction is good.
- Order, position and labels carry the meaning. Colour only helps.
- Show missing data as missing, with the reason.
- Say where time went, not why, unless a source proves the cause.

## What home shows through the season

| Stage | Under the gap chart and gap table |
|---|---|
| Races 1 to 4 | Pace in that race only, called one race; a link to last season |
| From race 5 | Forecast against result, team pace so far, the three races before |
| Off-season | Forecast against result, three numbers from the season, the next race |

Full season tables live on the season review page, never on home. Five races is the switch because in 2026 the average miss against the season gap fell from 0.45 s a lap after one race to 0.27 s after five, and only to 0.23 s after ten.

## Changing charts after launch

The set of charts is a starting point. Tomasz will judge it on the live site and add or drop charts from there.

- Each chart is its own block with its own data, heading and note, so it can be added, moved or removed without touching the others.
- A new chart answers one question, stated in its heading, and uses the colours and rules above.
- The gap chart, the gap table and the tyres stay unless Tomasz says otherwise.

## Motion

The followed car's line draws in once, over 1.4 s. Nothing else moves. With reduced motion switched on, nothing moves.

## Accessibility

WCAG 2.1 AA is the floor: 4.5:1 for text, 3:1 for chart marks.

| Colour | On petrol | On band |
|---|---|---|
| Chalk | 12.6 | 10.1 |
| Muted | 7.2 | 5.8 |
| Pink | 6.2 | 4.9 |
| Line | 6.2 | 5.0 |
| Rule | 4.2 | 3.3 |
| Soft, the lowest tyre | 4.9 | 3.9 |

- Rule and the tyre colours are for marks, never for text.
- Keyboard focus is a 2 px pink outline, offset 2 px.
- Buttons are at least 48 px tall on a phone.
- Every chart has a text description, and its numbers are also on the page as text.

## Voice

Plain and short, with a light touch. State the finding, then the number. Say "our favourite", not "the model's modal outcome". Use "they" for a driver when a pronoun is needed. No hype, no betting language.
