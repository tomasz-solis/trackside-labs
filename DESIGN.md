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
    fontFamily: "'Sofia Sans Condensed', sans-serif"
    fontSize: "21px"
    fontWeight: 500
    lineHeight: 1
  number:
    fontFamily: "'Sofia Sans Condensed', sans-serif"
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

Sofia Sans for sentences. Sofia Sans Extra Condensed for the finding and section headings only. Sofia Sans Condensed for table rows, labels, small headings, the logo name and every number. Tomasz picked it on 2026-12-27.

| Level | Size and weight | Use |
|---|---|---|
| Display | 50 to 88 px, 800 | One finding per page |
| Headline | 36 px, 700 | Section headings |
| Row | 21 px, 500; names 700 | Table rows; 22 to 24 px in the gap table; 17 to 19 px in dot charts on a phone |
| Number | 19 px, 500, tabular figures | Values, axis labels; 16 to 18 px in dot charts on a phone |
| Body | 17 px, 400; lead 18 px, notes 16 px | Text; the lead is at most 46 characters wide, chart notes run the full width |

## Layout

- Full width, with page padding of 16 to 56 px. Sections sit 64 px apart, 52 px on a phone.
- Flat: hairlines, no shadows, no cards, no rounded panels.
- Two columns above 820 px, one below. The gap table folds at 980 px, because its ten columns need 930.
- Every page opens with the finding as a headline, a lead of one to four short sentences, then the main chart.
- The finding follows a fixed rule. If the predicted winner missed the podium, that is the headline: "Favourite Hadjar finished eighth", or did not finish, did not start, was disqualified. The lead says who won and from where. That driver starts as driver 1 if they have a line on the chart. Otherwise the headline is who won and by how much, then where second place gained and lost, the stops, and what the predicted winner did. The predicted winner is the favourite of the last race prediction saved before the race, whichever session it followed.
- The menu is Races, Teams, Season predictions, Accuracy. Season predictions opens the newest one; each prediction keeps its own address and never changes. Races opens the last race with a result. `/charts` keeps its address, picks its races from the data and is not in the menu.
- Season pages carry the year in their address, so a link to 2026 shows 2026 forever. The menu and home use the newest season with a finished race. The line that says how many races a page covers also links to the same page of the other seasons: "2027, after 1 race. Also: 2026."
- The logo is a driver's helmet from the front, chosen by Tomasz on 2026-12-25 because it has personality. The race line in the visor makes the eyes, three chart bars make the mouth. The tab icon is the same face without the stripe and the bars. The Streamlit app keeps the older diamond.
- The data car, a race car made of chart bars with the same driver in it, appears from time to time: on the page-not-found page now, later on share images and blog posts. It shows no data, so it never stands beside a chart, and never on more than one place in a page.
- No sideways scrolling from 320 to 1440 px.

## Charts and tables

**Race dropdown.** One button at the top of a race page opens a list of the season's races in calendar order, the next one included: three columns, two on a phone, the current race marked. "Also: 2026" beside it leads to another season. The entries are links, so each race has its own address and the arrow keys never change the page. Race names in tables lead to the same pages.

**Driver picker.** Three boxes above the gap chart: driver 1, driver 2 and who they are measured against. It starts with the winner as benchmark and second and third as the drivers, unless the headline is about somebody else. Picking a driver who is already shown swaps the two. A retired car cannot be the benchmark. The three boxes share one row and stay in view while the reader scrolls, on a phone too.

**Gap chart.** The main chart. Seconds to the benchmark on every lap: benchmark flat in chalk, driver 1 in pink, driver 2 in Cyan and thinner. Ahead is up. Safety car laps are bands. Each pit stop is a dot in the colour of the new tyre. Names and final gaps sit at the line ends, with no separate legend for cars.

**Reading a chart.** Pointing at the gap chart, or dragging the handle under it, shows that lap: each car's gap in words, who stops and whether the safety car is out. The arrow keys move the handle and a screen reader reads the same text. Team against team works the same way, race by race.

**Gap table: "Where every second went".** Sits right under the gap chart on home and on the race page. All cars against the benchmark, the three picked ones marked, with start, position after lap 1, opening lap, stops and safety cars, racing laps, gap and tyres by lap. Each part is a number plus a bar, and all bars on screen share one scale. The team stands beside each name in Muted, never in a team colour.

- Lapped cars show "+1 lap", retired cars the laps they completed, "Out, 23 laps", non-starters "Did not start", as in the official result.
- The note under it runs the full width.
- If the official result adds time to a car, a note says so.
- The lap a car retired on is not counted: no position after lap 1 for a car out on lap 1, and a retirement in the pits is not a stop.
- A race without usable lap times shows start, lap 1 and tyres only, under the heading "Start, first lap and tyres", and says why.
- On a phone each car becomes a small block. Eight cars and any picked one show first, with a button for the rest.

**Qualifying to race.** Two ordered lists joined by lines. The picked drivers and the benchmark are in their colours, everyone else steps back to Hairline. Before a race it shows predicted qualifying and predicted race.

**Predicted and finished.** One row per driver: an empty circle at the predicted place, a filled one where they finished, joined by a line. Green is higher than predicted, orange lower, grey the same place or out of the race. It replaced the forecast range chart, which was too busy.

**Ranking.** One chart per measure, every team, fastest first, then by the typical gap to that team. The order stays the same whoever the reader measures from. On `/teams/2026` all of them measure from the same team: "Measured against" lists every team and starts at the fastest one over a race distance; there is no choice called "the fastest". Every chart shows how much slower a car was, so further left is always faster, and sentence and chart measure from the same team. Teams the reader picked are pink and cyan in the rows too. Never compare with the middle of the field: Tomasz found it "weird" (2026-12-25).

**Race pace.** Stays: Tomasz calls it "VERY clear". One dot per race. From race 5, a bar for the median and a line for its 95% range. Each name links to the team's page, where its own row has the Band background.

**Top speed.** The same rows, in km/h. Say what a car reaches, never that it has more power. In every measure one team is the fastest. The others are "clearly slower" when the whole range of the race-for-race difference is above zero, and "too close to separate" from it otherwise, never "one of the fastest". Most teams are level on top speed, so its sentence gives the spread instead: how close the field is, and a last team only when it is more than twice as far off as the next one.

**Corners.** The same rows and rules in percent. Slow, medium and fast stand side by side on one scale, all three at once, never behind a choice. A team page has one small chart with its three kinds together, each against the fastest team there. The sentence names one fastest team per kind and counts the teams too close to it. Side by side the axis has fewer labels.

**Two drivers.** On `/teams/2026/drivers` for any two drivers of the season, and on every team page for its own pair. The lists are grouped by team, from the fastest. The second driver is the teammate of the first until the reader picks another. Both names stand in the heading in their colours. Two plots, qualifying and race, one dot per weekend in the colour of the faster driver, who sits on that side of zero. Pink never means better: it is the first name. The scale fits the pair: nine in ten of its weekends, the rest on the edge with their value, above or below the dot where two would overlap. One scale for every team made close pairs look level. From race 6, a line for the median and a band for its range. When the range touches zero the count comes first, such as "faster in 13 of 23 qualifying sessions: too close to call", without seconds and never with "led". Two drivers who never met get one sentence and no plots. Two drivers who mostly shared a car are compared in those races only; races left out are named under the plots. For drivers of different teams the page says that the gap is car and driver together, and which car was faster. It gives no seconds for the cars: those come from other laps, so the difference would not be the driver.

**Where the time goes.** The qualifying gap of two drivers in four rows: slow, medium and fast corners, and straights. One dot per weekend, left for the first driver and right for the second, in the colour of the one who gained. The four add up to the gap of that weekend. A driver is named only where the whole range is on one side of zero. Four parts are four chances to be wrong, so each range is wider than elsewhere (98.75%) and takes eight weekends. Two measures were tried and left out, because they changed at random between the halves of the season: the lowest speed in a corner between teammates, and pace on fresh against worn tyres.

**Throttle and brake.** Beside it on a wide screen and under it on a phone, for the same two laps: who spent more of the lap at full throttle and who braked more, in percent of the lap. Same rows, sides and ranges as the part above, with "more" in place of "faster". Asked for by Tomasz for drivers, 2026-12-27, after he agreed to leave a team's braking out. With one race picked, the sentence gives what each driver had, or "Braking: data not available." Say that more is not faster, and with two cars that part of the difference is the car.

**One race.** On the team pace page and on the drivers page the last box picks a race; it starts at "All races". With a race picked, every dot chart draws that race alone: one large dot a row and its number, on a scale that fits that race. Tomasz could not find his race among the other dots (2026-12-27). A thin line in Rule marks the row's usual race, without a range. Teams are ranked by that race, fastest first; a team without a value comes last with a dash. The sentence above speaks of the race: who was the fastest, and how each picked team did against the benchmark and against its own usual race. Charts along the season keep every race: the picked one is read out, and in the plots of two drivers the others are faint. With all races shown, a dot names its race and value on hover, and a click on it picks the race; the box does the same by keyboard. On a phone the four boxes stand two and two and stay in view, except when it is held sideways. Charts side by side start at one height, however long the sentences above them are.

**The track beside the cars.** On the team pace page, the track in one narrow column and the cars in a wide one. The track: percent of a qualifying lap in slow, medium and fast corners and on straights, which add up to 100, then braking and full throttle, which overlap with them. The cars: one small ranking for each of the four parts, headed by its share of the lap, always with all three chosen teams, the benchmark at 0.00. They show seconds behind the benchmark, the mean of a team's cars in Q1, on one scale, with the same ranges as for two drivers. A fifth ranks full throttle in percent of the lap, most first; over the season it is the average of the races all three have, and a sentence says which difference is clear. A team without a clear signal keeps its row, with a dash. Say what happened, never that a track suits a car: a team's strengths elsewhere did not predict its qualifying gap at the next track (`docs/MODEL_LEDGER.md`, 2026-12-27). Braking has a heading beside the cars too, with the reason why it has no number: two cars of one team differ in it as much as cars of two teams. Never leave out a row the track has without saying why. A track without a corner map, or with a wet qualifying, has no row values and says why.

**Team against team.** Two teams against a third, race or qualifying pace. One dot per race, and from race 5 a line for the median of the last five.

**Places off.** How far a prediction was from the result, for the average driver, on `/accuracy/2026`. The number is the average, not the middle race, so it agrees with the season verdicts. One row for the prediction, on the Band background, and one for each simple guess anyone could make at the same time, best first. The prediction gets no better place than it earned. All rows cover the same races. A guess knows only results from before the weekend, so never the sprint of the same weekend, and the order of the last practice counts only against predictions made after FP3. The prediction beats a guess only when the range of the race-for-race difference stays on its side of zero.

**Accuracy, race by race.** Two charts side by side, qualifying left and the race right. One pink bar per race in the order they were run, starting at zero, so shorter is better, with the number at the end and a white line for the average of the season. Every moment and both sessions share one scale, so a new pick moves the bars and not the axis. A race without a prediction keeps its row and says so, and the note gives the reason. Above the chart: how far off on average, then the first half of the races against the second, called the same under 0.2 places apart. From twelve races on. It is the main chart of the page and stays: readers find it easy to read (Tomasz, 2026-12-30).

**Accuracy, the trend.** Right under the bars, two charts side by side. Zero is at the bottom, so a falling line means closer. A chalk dot for every race, joined by a thin line because single dots were hard to follow, and a thick pink line for the average of the last five predicted races, with its last value at the end. Both lines pass over a race without a prediction; the note under the bars gives the reason. Pointing at a race says how far off it was and what happened. It shares its scale with the bars. Above the chart: where the thick line starts and ends.

**Every driver in every race.** A grid under the line: one row per driver, the easiest to predict on top, one column per race. Chalk within one place, then two darker steps, `--worse` from seven places on. A cross is a car out of the race, which counts for nothing in the number at the end of the row. An empty square has nothing to compare. A driver needs six finished races for a number and stands last without one. Pointing at a square gives both places in words, and screen readers get them for every square.

**Model versions.** Hidden until the reader ticks the box beside the dropdown. Then a line and a label mark the first race of each version, and a list under the charts says in one line what every version changed, also those no race used. The lines live in `site/lib/versions.ts`; a test fails when the version in `config/default.yaml` has none.

**Furthest off, and why.** The three sessions furthest off with what happened in them, never with another way to measure them. For a race: cars that retired, did not start or were disqualified, each in its own words, and which of the predicted top ten were among them, a red flag, laps behind a (virtual) safety car, rain, and the biggest miss among the finishers. For qualifying: who the last practice had right and a prediction made after FP3 had wrong, who set no time when it counted, a red flag, rain. A count is named only when it is at least two above the season's middle race, and rain from five cars on wet tyres. That a prediction was made before the grid was known is never a reason: that is the point of a prediction (Tomasz, 2026-12-26). These are facts about the race, not a measured share of the miss.

**Predictions as practice goes on.** One row per moment a prediction was made, from before the weekend to after FP3, with the chosen one on the Band background. Every row covers the same races, because averages over different races compare hard weekends with easy ones.

**Did the predicted winner win?** One circle per predicted race, filled when that driver won: the predicted winner above, the driver fastest in qualifying below.

**Adding up a gap.** Bars that each start where the last one ended, finishing on the total.

Every chart and table keeps to these:

- One chart answers one question and opens with its finding in one sentence, written for an average fan. Detail sits folded below it.
- Say what the unit is and which direction is good.
- Order, position and labels carry the meaning. Colour only helps.
- Show missing data as missing, with the reason.
- Say where time went, not why, unless a source proves the cause.

**The name above the finding.** Home and every race page carry the race and its year in a small Muted line above the heading, because a finding such as "Favourite Hadjar finished eighth" does not say which race it is about. Page titles start with the race, team or topic and say "F1", which describes the content. The name and the logo never hold it.

**Teammates head to head.** The Drivers page opens with one table: every pair of teammates, from the fastest team, with the score of sessions won and the typical gap when it is clear. It stands above the choice of drivers, because that choice does not change it. It is not a third tab.

**Pictures for shared links.** `app/share` draws one per race and one for all other pages, 1200 by 630, in the site's own fonts and colours: the race, its finding, and how the gap of the second car adds up, or the predicted first five. The credit for the timing data is on every one.

## Team pages

The teams tab is two pages for each season: `/teams/2026` for the cars and `/teams/2026/drivers` for the drivers, with links to both right under the header. Four pages, one for each measure, were one split too many. One page behind tabs that steered only the first chart "mixes the data" and was "messy" (Tomasz, 2026-12-26). Three rules keep them clear:

- Every subject has its own heading, with a line above it. The cars go pace, two teams race by race, where the time goes in qualifying, top speed, corners.
- One row of choices stays in view and steers everything below it. No choice appears twice.
- A choice for one chart only stands inside the section of that chart. So far that is race or qualifying pace for two teams race by race.

Each team name leads to that team's page, which is about that team only. It opens with the gap to the fastest team of the season, then one headed section each for race pace, top speed, corners, its two drivers and where the time goes between them, with its own row marked and no choices. Folded: that team against others race by race, and the drivers and the car in numbers, where the gaps are to the fastest car of each race. A team too close to the fastest says that in its headline, and in how many races it was behind. Before race 5 it speaks of the last race only and says so.

## Accuracy page

`/accuracy/2026` answers one question: how far were predictions from the real qualifying and race. It opens on the predictions made before the weekend. One choice, which stays in view, changes them to after FP1, FP2 or FP3 and steers everything between the opening and the end. Predictions made after sprint qualifying or qualifying are not on this page: the challenge is to predict from practice at most (Tomasz, 2026-12-30). Sprint weekends have no FP2 or FP3 and say so. Sprint weekends take no column after FP2 or FP3. The order: one bar per race, the trend, every driver in every race, one race against the real result (folded, with its own race choice, opening on the last one), furthest off and why, the predicted winners, predictions as practice goes on, then folded the simple guesses and every race in numbers. Qualifying is always on the left and the race on the right, as in a weekend. It shows the predictions as saved, from every version of the model that season.

## Admin page

It lives in `src/admin`, on its own address, and loads the public site's stylesheet, so a colour or a type size changes in one place. It has no scripts.

- The headline is the state of the forecasts, and the button to update them stands beside it.
- Under it, four checks: forecasts, hourly updates, sign-ins and the live model. Green is OK, yellow is for review, red is a problem. Each state has its own shape and word, so colour is never alone, and one line gives the reason. What could not be read is yellow, never green. The same marks stand in the tables below. The colours are `--ok`, `--review` and `--problem` in `admin.css`, for this page only.
- Everything on the right starts on one line: the button, the third check, the right half of every section and the fourth team.
- One race dropdown steers the entries and the line-up below it. It lists only races still to come.
- Penalties on the left, stand-in drivers on the right, then the line-up with every change marked in words, then the last updates and the forecasts.
- Last, the models that run beside the live one: qualifying on the left, the race on the right, each difference in words with where it stands against the rule for a swap. Until the season has a result it shows the season before.
- An error stands at the form it belongs to, says that nothing was saved and keeps what was chosen.

## Before a race

The page of a race without a result opens with the predicted winner, second and third, and when the race starts. Then the predicted order in qualifying on the left and in the race on the right, and when each session starts, in the reader's own time. Without scripts, and in the sentence at the top, it is UTC. Without a prediction it says that none has been saved yet. It gives no win chance in the headline and never says "gained" about a race that has not been run.

Home has one line above its headline that leads there: "Next race Bahrain", the day and the predicted winner. Between the start of a race and its result the line reads "Result to come".

## Season review

`/2026` exists from race 5 on, when an order starts to mean something. It has no place in the menu; home leads to it.

1. The opening: who won the most races, then three facts: the points lead of a driver, of a team, and how often the predicted winner won. The words hold in any week, so they never call anybody champion.
2. **The title race.** Points to a third driver after every race, with the same three boxes as the gap chart. It starts with second and third against the leader.
3. Driver points on the left; team points and team pace on the right. A bar starts at zero and has no track behind it.
4. **How close every race was.** Winner, margin, predicted winner, and the part of the race where second place lost most. A bold name in the predicted column is a hit. A note gives the reason for every race without a prediction or a margin. On a phone each race takes two lines and the last column goes.

Points are worked out from the race files, with sprints and the official rule for ties. For 2026 all 25 drivers and 11 teams match the official table: points, wins and order. A race stopped early pays fewer points and the files do not say so; check the table after one.

## What home shows through the season

Home opens with the finding of the last race. When the predicted winner missed the podium and one part of the race cost them most, the lead says which part and how many seconds. The line under it links to the whole race, and one more line says what the site is.

Then the gap chart and the gap table, with the driver boxes in view. A line marks where the season starts, and the boxes stay behind there, because they do not steer team pace. Below the line, team pace and race wins are on the left and prediction against result is on the right. On a phone, team pace comes first and race wins last:

| Stage | Team pace | Race wins |
|---|---|---|
| Race 1 | "Team pace in one race": that race only, with the race from which there is an order and a link to the review of last season | Not shown |
| Races 2 to 4 | The same, for the last race | Who won the most, and up to three races before |
| From race 5 | "Team pace after 8 races", with a link to qualifying, top speed and corners | The same, with a link to the review of this season |
| Off-season | The whole season, until the next one has a finished race | The same |

A team without a number has its reason in the note under the chart: how many measured races it has, or that it was not measured in that race.

Full season tables live on the season review, never on home. Five races is the switch because in 2026 the average miss against the season gap fell from 0.45 s a lap after one race to 0.27 s after five, and only to 0.23 s after ten.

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
- The admin login is a button at the end of the footer on every page, drawn like the dropdown boxes. It leads to the app's own address; the login never lives on the site itself.
- Every chart has a text description, and its numbers are also on the page as text.

## Voice

Plain and short, with a light touch. State the finding, then the number. Write "prediction", never "our prediction", "we predicted" or any other "we" or "our", and never praise the result: "closer in the second half", not "our predictions got better" (Tomasz, 2026-12-26: "weird and bragging"). A test reads every built page for these words. Use "they" for a driver when a pronoun is needed. No hype, no betting language.
