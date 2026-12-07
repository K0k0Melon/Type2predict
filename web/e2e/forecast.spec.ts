import { expect, test } from "@playwright/test";
import path from "node:path";

const photo = path.resolve(process.cwd(), "../data/e2e/synthetic/photos/meal_00.png");

async function median2h(page: import("@playwright/test").Page): Promise<number> {
  return Number(await page.getByTestId("p50-8").innerText());
}

test("disclaimer, forecast, photo meal estimate -> edit -> forecast updates", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("dialog")).toContainText("not a medical device");
  await page.getByRole("button", { name: "I understand" }).click();
  await expect(page.getByTestId("disclaimer-banner")).toBeVisible();
  await expect(page.getByTestId("glucose-chart").locator("canvas").first()).toBeVisible();
  await expect(page.getByTestId("p50-8")).toBeVisible();
  const before = await median2h(page);

  await page.getByRole("button", { name: "Log meal" }).click();
  await page.getByTestId("photo-input").setInputFiles(photo);
  await expect(page.getByTestId("estimate")).toContainText("g carbs");
  await expect.poll(() => median2h(page)).not.toBe(before);
  const withEstimate = await median2h(page);
  expect(withEstimate).toBeGreaterThan(before);

  const carbs = page.getByLabel("Carbohydrates (g)");
  const estimated = Number(await carbs.inputValue());
  await carbs.fill(String(Math.round(estimated + 80)));
  await page.getByRole("button", { name: "Save & confirm" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect.poll(() => median2h(page)).toBeGreaterThan(withEstimate);
});

test("unit toggle switches to mmol/L", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "I understand" }).click();
  await expect(page.getByTestId("p50-8")).toBeVisible();
  await page.getByRole("button", { name: "mmol/L" }).click();
  await expect(page.getByTestId("p50-8")).toHaveText(/^\d{1,2}\.\d$/);
});
