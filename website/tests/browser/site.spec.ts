import AxeBuilder from '@axe-core/playwright';
import {expect, test, type Page} from '@playwright/test';

const PAGES = ['', 'docs/intro', 'docs/hyperplane/decide', 'docs/hyperplane/remember', 'docs/cider/decide', 'docs/cider/generate', 'docs/together/hybrid-routing', 'docs/reference/limits'];

// React ignores input that arrives before it takes over the server-rendered page.
async function open(page: Page, path: string) {
  await page.goto(path);
  await expect(page.locator('html')).toHaveAttribute('data-has-hydrated', 'true', {timeout: 15_000});
}

for (const path of PAGES) {
  for (const colorScheme of ['light', 'dark'] as const) {
    test(`/${path} is accessible, quiet and fits a phone in ${colorScheme}`, async ({page}) => {
      await page.emulateMedia({colorScheme});
      await page.setViewportSize({width: 390, height: 800});
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
      await page.goto(path);
      await expect(page.locator('h1')).toHaveCount(1);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
      // Wide tables become focusable once React has measured them.
      await expect(async () => {
        const {violations} = await new AxeBuilder({page}).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
        expect(violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target).join(' | ')}`)).toEqual([]);
      }).toPass({timeout: 10_000});
      expect(errors).toEqual([]);
    });
  }
}

test('the decision field abstains near the boundary', async ({page}) => {
  await open(page, 'docs/hyperplane/decide');
  const widget = page.getByRole('region', {name: 'Drag the ticket across the boundary'});
  await expect(widget).toContainText('clears the 80.0% threshold');
  await widget.getByRole('slider', {name: 'Support evidence'}).fill('0.66');
  await expect(widget).toContainText('is below the threshold');
  const plot = await widget.getByRole('img').boundingBox();
  await page.mouse.click(plot!.x + plot!.width * 0.15, plot!.y + plot!.height * 0.3);
  await expect(widget.locator('[aria-live]')).toContainText('support');
});

test('a recorded outcome replaces the model call', async ({page}) => {
  await open(page, 'docs/together/hybrid-routing');
  const lab = page.getByRole('region', {name: 'Route a ticket'});
  await expect(lab).toContainText('Cider chooses from the shortlist');
  await lab.getByRole('button', {name: 'Yes'}).click();
  await expect(lab).toContainText('case-001 went well for support');
  await lab.getByRole('button', {name: 'Duplicate charge'}).click();
  await expect(lab).toContainText('Cider is not asked');
});

test('outcomes move the pick', async ({page}) => {
  await open(page, 'docs/hyperplane/remember');
  const widget = page.getByRole('region', {name: 'Change what happened'});
  await expect(widget.locator('[aria-live]')).toContainText('support');
  await widget.getByRole('checkbox', {name: 'case-097'}).check();
  await expect(widget.locator('[aria-live]')).toContainText('billing');
});

test('search finds a page and follows it', async ({page}) => {
  await open(page, '');
  await page.keyboard.press('ControlOrMeta+k');
  await page.getByRole('searchbox').fill('rollback');
  await page.getByRole('dialog').getByRole('link').first().click();
  await expect(page).toHaveURL(/\/docs\//);
  await expect(page.getByRole('dialog')).toBeHidden();
});

test('the language choice follows the reader', async ({page}) => {
  await open(page, '');
  await page.getByRole('tab', {name: 'G#'}).click();
  await open(page, 'docs/start/first-decision');
  await expect(page.getByRole('tab', {name: 'G#'}).first()).toHaveAttribute('aria-selected', 'true');
});
