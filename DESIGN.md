---
name: Trackside Labs
description: "The new public site: a petrol timing screen, chalk text, the reader's driver in pink, tyre colours only on tyres."
colors:
  petrol: "#0c2b31"
  band: "#143c44"
  hairline: "#2c565d"
  rule: "#5f8f93"
  cyan: "#4fd0ff"
  muted: "#9dbab6"
  chalk: "#e4eeea"
  pink: "#ff7ab0"
  better: "#5fe0b0"
  worse: "#ff8a5c"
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

A timing screen that explains the race. The reader picks two drivers and a benchmark, and every chart follows. The numbers do the talking.

It is not a betting site, a dashboard template or official F1 branding. No carbon fibre, checkered flags, team liveries or speed effects.

## Colours

| Name | Hex | Use |
|---|---|---|
| Petrol | `#0c2b31` | Page background |
| Band | `#143c44` | Highlighted row, safety car laps |
| Hairline | `#2c565d` | Borders between rows and sections |
| Rule | `#5f8f93` | Zero lines, connecting lines, dots, bars of cars nobody picked |
| Cyan | `#4fd0ff` | Driver or team 2 |
| Muted | `#9dbab6` | Notes, axis labels, table headings |
| Chalk | `#e4eeea` | Text, the benchmark's line, medians |
| Pink | `#ff7ab0` | Driver or team 1 |
| Better | `#5fe0b0` | Finished higher than predicted |
| Worse | `#ff8a5c` | Finished lower than predicted |

- Pink, Cyan and Chalk mark driver 1, driver 2 and the benchmark, and the boxes that pick them carry the same colours. A car is never coloured for a reason the reader has to be told.
- Pink is never decoration or a button fill. The focus outline, the logo and the data car are its only other uses.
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
| Body | 17 px, 400; lead 18 px, notes 16 px | Text; the lead is at most 46 characters wide, chart notes run the full width |

## Layout

- Full width, with page padding of 16 to 56 px. Sections sit 64 px apart, 52 px on a phone.
- Flat: hairlines, no shadows, no cards, no rounded panels.
- Two columns above 820 px, one below.
- Every page opens with the finding as a headline, a lead of one to four short sentences, then the main chart.
- The finding follows a fixed rule. If our favourite missed the podium, that is the headline, with the odds we gave and who won, and the favourite starts as driver 1. Otherwise it is who won and by how much, then where second place gained and lost, the stops, and what our favourite did.
- The logo is a driver's helmet from the front, chosen by Tomasz on 2026-12-25 because it has personality. The race line in the visor makes the eyes, three chart bars make the mouth. The tab icon is the same face without the stripe and the bars. The Streamlit app keeps the older diamond.
- The data car, a race car made of chart bars with the same driver in it, appears from time to time: on the page-not-found page now, later on share images and blog posts. It shows no data, so it never stands beside a chart, and never on more than one place in a page.
- No sideways scrolling from 320 to 1440 px.

## Charts and tables

**Driver picker.** Three boxes above the gap chart: driver 1, driver 2 and who they are measured against. It starts with the winner as benchmark and second and third as the drivers, unless the headline is about somebody else. Picking a driver who is already shown swaps the two. A retired car cannot be the benchmark. The three boxes share one row and stay in view while the reader scrolls, on a phone too.

**Gap chart.** The main chart. Seconds to the benchmark on every lap: benchmark flat in chalk, driver 1 in pink, driver 2 in Cyan and thinner. Ahead is up. Safety car laps are bands. Each pit stop is a dot in the colour of the new tyre. Names and final gaps sit at the line ends, with no separate legend for cars.

**Reading a chart.** Pointing at the gap chart, or dragging the handle under it, shows that lap: each car's gap in words, who stops and whether the safety car is out. The arrow keys move the handle and a screen reader reads the same text. Team against team works the same way, race by race.

**Gap table: "Where every second went".** Sits right under the gap chart on home and on the race page. All cars against the benchmark, the three picked ones marked, with start, position after lap 1, opening lap, stops and safety cars, racing laps, gap and tyres by lap. Each part is a number plus a bar, and all bars on screen share one scale. The team stands beside each name in Muted, never in a team colour.

- Lapped cars show "+1 lap", retired cars "Out, lap 23", non-starters "Did not start", as in the official result.
- The note under it runs the full width.
- If the official result adds time to a car, a note says so.
- On a phone each car becomes a small block. Eight cars and any picked one show first, with a button for the rest.

**Qualifying to race.** Two ordered lists joined by lines. The picked drivers and the benchmark are in their colours, everyone else steps back to Hairline. Before a race it shows predicted qualifying and predicted race.

**Predicted and finished.** One row per driver: an empty circle where we predicted them, a filled one where they finished, joined by a line. Green is higher than predicted, orange lower, grey the same place or out of the race. It replaced the forecast range chart, which was too busy.

**Team pace.** Stays: Tomasz calls it "VERY clear". One dot per race. From race 5, a bar for the median and a line for its 95% range. Each name links to the team's page, where its own row has the Band background.

**Top speed.** The same rows as team pace, in km/h against the middle car, further right is faster. Say what a car reaches, never that it has more power. A range that crosses zero is "level with the middle car".

**Teammates.** Two plots, qualifying and race, one dot per weekend in the colour of the faster driver, who sits on that side of zero. Drivers go by the order of their codes, so pink never means better. The scale is the same for every team; a gap beyond 1.5 s sits on the edge with its value. From race 6, a line for the median and a band for its range. A range that touches zero reads "too close to call" and names nobody. A stand-in is a separate pair, named under the plots.

**Team against team.** Two teams against a third, race or qualifying pace. One dot per race, and from race 5 a line for the median of the last five.

**Adding up a gap.** Bars that each start where the last one ended, finishing on the total.

Every chart and table keeps to these:

- One chart answers one question and opens with its finding in one sentence, written for an average fan. Detail sits folded below it.
- Say what the unit is and which direction is good.
- Order, position and labels carry the meaning. Colour only helps.
- Show missing data as missing, with the reason.
- Say where time went, not why, unless a source proves the cause.

## Team pages

`/teams` ranks the cars and leads to one page per team. A team page opens with the gap to the fastest car, then race pace and top speed side by side, the two drivers, and two folded parts: that team against others race by race, and every race in numbers. Teams whose ranges overlap the fastest one's share the headline. Before race 5 it speaks of the last race only and says so.

## What home shows through the season

| Stage | Under the gap chart and gap table |
|---|---|
| Races 1 to 4 | Pace in that race only, called one race; a link to last season |
| From race 5 | Predicted and finished, team pace so far, the three races before |
| Off-season | Predicted and finished, three numbers from the season, the next race |

Full season tables live on the season review page, never on home. Five races is the switch because in 2026 the average miss against the season gap fell from 0.45 s a lap after one race to 0.27 s after five, and only to 0.23 s after ten.

## Changing charts after launch

The set of charts is a starting point. Tomasz will judge it on the live site and add or drop charts from there.

- Each chart is its own block with its own data, heading and note, so it can be added, moved or removed without touching the others.
- A new chart answers one question, stated in its heading, and uses the colours and rules above.
- The gap chart, the gap table and the tyres stay unless Tomasz says otherwise.

## Motion

Driver 1's line draws in once, over 1.4 s. Nothing else moves. With reduced motion switched on, nothing moves.

## Accessibility

WCAG 2.1 AA is the floor: 4.5:1 for text, 3:1 for chart marks.

| Colour | On petrol | On band |
|---|---|---|
| Chalk | 12.6 | 10.1 |
| Muted | 7.2 | 5.8 |
| Pink | 6.2 | 4.9 |
| Cyan | 8.4 | 6.7 |
| Better | 9.1 | 7.3 |
| Worse | 6.4 | 5.1 |
| Rule | 4.2 | 3.3 |
| Soft, the lowest tyre | 4.9 | 3.9 |

- Rule and the tyre colours are for marks, never for text.
- Keyboard focus is a 2 px pink outline, offset 2 px.
- Buttons are at least 48 px tall on a phone.
- Every chart has a text description, and its numbers are also on the page as text.

## Voice

Plain and short, with a light touch. State the finding, then the number. Say "our favourite", not "the model's modal outcome". Use "they" for a driver when a pronoun is needed. No hype, no betting language.
