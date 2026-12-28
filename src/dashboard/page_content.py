"""Static markdown/HTML content for dashboard pages."""

MODEL_INSIGHTS_MARKDOWN = """
### How the model works

One model makes both the qualifying and the race forecast.

**1. Team strength**
- Blends the pre-season baseline with this season's results.
- Moves trust to this season fast: 45% at race 1, 95% from race 4.

**2. Qualifying**
- Uses the weekend's practice pace, or pre-season testing runs if there is no practice yet.
- From race 5, adjusts each car for the track: top speed, corner speeds and tyre wear.
- Adds team and driver adjustments, then runs 300 simulations.
- Shows the projected grid and a likely range for each driver.

**3. Race**
- Starts from the actual grid once qualifying is done, the predicted grid before that.
- Simulates the race lap by lap: pace, tyre wear, strategy, overtaking and retirements.
- Sprints have less randomness and a stronger grid effect.
- Win and podium odds are how often a driver finishes first or in the top 3 across 300 simulations.
- Shows a likely range for each driver.

**4. Learning**
- Each saved forecast is scored against the result. The misses set how wide each driver's band is.
- Per-driver and teammate errors are tracked but no longer shift the order: since 3.6, tests showed the shift made forecasts slightly worse.
- Since 3.7, results also set how much the Grand Prix forecast leans on the grid, once 4 races are in.
- Since 3.8, a ridge model refitted on earlier races sets the qualifying order, and the race starts from it.
- Since 3.9, the race forecast no longer re-ranks drivers who move too little from the grid: on the replay that rule made forecasts worse.
- Since 3.10, the qualifying ridge model is fitted only on what each forecast can see. Before practice it leaves practice pace out instead of filling it with a stand-in.
- Since 3.11, in the first 4 races of a season, before that ridge model can run, the order of the last practice counts for half of the qualifying order.
- It skips replays, duplicate runs and missing or partial results.

**5. Model changes**
- A new component must pass promotion gates before it is added.
- Every change is measured on a replay of the season against a seed-noise floor.

**6. What 2026 showed**
- The grid predicts the race better than simulated pace, so the race forecast leans on qualifying.
- Car traits by track help the qualifying forecast. For the race the gain was too small to measure.
- Practice barely improves the forecast: about 0.1 places for qualifying, none for the race.
- A ridge model stacked on this forecast beats it for qualifying and ties for the race, which is why it has served the qualifying order since 3.8.
- Letting race passes read tyre age made the race forecast slightly worse, because strategies are drawn at random, not predicted. It stays off until strategy choice uses pace.
"""

QUALIFYING_HYPERPARAMETERS_MARKDOWN = """
**Qualifying:**
- Team 60%, driver 40% to start
- Served order: the ridge model, once 4 earlier races are in. Until then, half this forecast and half the last practice order
- Practice pace when available, testing runs otherwise
- With no session data, weights rebalance and teammate and experience limits apply
- Learned band width applies once there is history
- Car traits by track: top speed, slow, medium and fast corners, tyre wear
- Output: projected grid and likely range
"""

RACE_HYPERPARAMETERS_MARKDOWN = """
**Race:**
- Pace weight starts at 40% and shifts with how hard the circuit is to pass on
- Grid influence depends on overtaking difficulty and starting position
- Driver skill is normalised with the grid and pace terms in each simulation
- Includes retirements, lap 1 incidents, strategy variation and safety cars
- Finish order by each driver's median simulated place
- Win and podium odds from the simulated finishing order, as whole percentages
"""

CONTACT_PAGE_HTML = """
<div class="contact-grid">
  <section class="contact-card">
    <h3>Links</h3>
    <div class="contact-link-stack">
      <a class="contact-link-row" href="https://github.com/tomasz-solis/trackside-labs" target="_blank" rel="noopener noreferrer">
        <span class="contact-link-row__label">GitHub</span>
        <span class="contact-link-row__value">trackside-labs</span>
      </a>
      <a class="contact-link-row" href="https://www.linkedin.com/in/tomaszsolis/" target="_blank" rel="noopener noreferrer">
        <span class="contact-link-row__label">LinkedIn</span>
        <span class="contact-link-row__value">Tomasz Solis</span>
      </a>
    </div>
  </section>
  <section class="contact-card">
    <h3>What it does</h3>
    <p>Forecasts every 2026 race weekend, learns from each result and tracks its own accuracy.</p>
    <ul>
      <li>Team strength from the baseline, testing and this season</li>
      <li>Qualifying and race simulations that use practice data</li>
      <li>Forecasts saved every session and scored after the race</li>
    </ul>
  </section>
</div>
<section class="contact-card contact-card--full">
  <h3>Disclaimer</h3>
  <p>Independent analytics project. Not affiliated with any racing series, team, or governing body.</p>
</section>
"""
