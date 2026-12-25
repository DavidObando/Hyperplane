# Documentation site

The source of <https://davidobando.github.io/Hyperplane/>, which covers Hyperplane and Cider. It uses
[Docusaurus](https://docusaurus.io/) and [Pagefind](https://pagefind.app/) search.

```sh
npm ci
npm start                # live preview; search needs a production build
npm run build            # fails on broken links and anchors
npm run serve            # preview the build, with search
npm run typecheck
npm test                 # widget arithmetic against values from the .NET engine
npm run test:samples     # compile the samples in docs/ and run those with output
npm run test:browser     # pages, widgets and accessibility in a built site
```

You need Node.js 24, Python 3 and the .NET SDK from [`global.json`](../global.json). To use an installed
Chrome instead of Playwright's Chromium, set `PLAYWRIGHT_CHANNEL=chrome`.

## Write a page

- Pages are in `docs/`; add each one to `sidebars.ts`. `docs/_home/` holds samples shown on the home page.
- Give every main sample in C# and G#, inside `<Tabs groupId="language">`.
- [`tests/verify_samples.py`](tests/verify_samples.py) explains the words that follow a fence language. Use `run`
  with an `Output` block where you can. `model` samples need weights, so CI only compiles them. Before changing
  one, run `python3 website/tests/verify_samples.py --models` with `qwen3:0.6b` pulled.
- Give the source and scope of every number. Say when a confidence is uncalibrated.

## Widgets

`src/components/` holds the interactive figures. `scoring.ts` repeats the heuristic head's arithmetic; change it
only together with `src/Hyperplane/Heads`. `RoutingLab` mirrors the no-download mode of
[Dispatch](../samples/Dispatch), and `RollbackTrace` replays tokens recorded from a real run.
Blue always means Hyperplane and orange always means Cider.

The G# grammar in `src/theme/prism-include-languages.ts` is copied from the
[gsharp website](https://github.com/DavidObando/gsharp/tree/main/website). Update it there first.

## Publish

[`docs.yml`](../.github/workflows/docs.yml) checks pull requests and deploys `main`. In the repository settings,
**Pages > Source** must be **GitHub Actions**. With **Deploy from a branch**, each push replaces the site with a
rendering of the root README.
