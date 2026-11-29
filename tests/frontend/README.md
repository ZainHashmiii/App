# Front-end check (simulated browser)

`harness.js` opens every page of the running website in jsdom, executes the real JavaScript, clicks buttons, uploads a CSV,
moves sliders and fails on any JavaScript error (46 checks).

```
# terminal 1
python run.py            # (the harness expects the site on port 5055; edit BASE in harness.js if you use another)
# terminal 2
npm install jsdom@24
node tests/frontend/harness.js
```
jsdom is not a real browser: it proves the scripts run and fill the pages, not how they look. Open the site in Chrome to judge visuals.
