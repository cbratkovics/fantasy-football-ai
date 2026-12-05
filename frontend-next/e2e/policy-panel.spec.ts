import { expect, test } from '@playwright/test'

test('published floor filter works without the API and keeps the table inside the mobile viewport', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await page.route('http://localhost:7860/**', route => route.abort())
  await page.goto('/performance#decision-policy')
  const panel = page.locator('#decision-policy')
  await expect(panel.getByTestId('interval-outcomes')).toBeVisible()
  await expect(panel.getByRole('columnheader', { name: 'Interval coverage' })).toBeVisible()
  await panel.getByRole('group', { name: 'Minimum floor threshold' }).getByRole('button', { name: '0', exact: true }).click()
  await expect(panel.getByRole('button', { name: '0', exact: true })).toHaveClass(/active/)
  expect(await panel.evaluate(e => e.scrollWidth <= e.clientWidth)).toBe(true)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})
