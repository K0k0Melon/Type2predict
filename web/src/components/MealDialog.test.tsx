import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { Meal } from "../api/client";
import { MealDialog, type MealApi } from "./MealDialog";

const estimated: Meal = {
  meal_id: "app-1",
  subject_id: "S001",
  ts: "2026-01-30T16:30:00Z",
  carbs_g: 62.7,
  carbs_low_g: 47,
  carbs_high_g: 81.5,
  protein_g: 30,
  fat_g: 6,
  fiber_g: 9,
  gi_class: "low",
  source: "estimate",
  confirmed: false,
  origin: "app",
  has_photo: false,
  estimate: {
    items: ["oatmeal x0.7"],
    carbs_g: 62.7,
    carbs_low_g: 47,
    carbs_high_g: 81.5,
    protein_g: 30,
    fat_g: 6,
    fiber_g: 9,
    gi_class: "low",
    confidence: 0.6,
    estimator_name: "stub",
    estimator_version: "1",
    notes: "",
  },
};

function mockApi(): MealApi {
  return {
    createMeal: vi.fn().mockResolvedValue(estimated),
    updateMeal: vi.fn().mockResolvedValue({ ...estimated, confirmed: true }),
    deleteMeal: vi.fn().mockResolvedValue(undefined),
  };
}

const props = { subjectId: "S001", asOf: "2026-01-30T16:30:00Z", tz: "UTC" };

describe("MealDialog", () => {
  it("photo -> estimate -> user edit -> save confirms with the edited carbs", async () => {
    const api = mockApi();
    const onChanged = vi.fn();
    const onClose = vi.fn();
    render(<MealDialog {...props} meal={null} api={api} onChanged={onChanged} onClose={onClose} />);
    const file = new File(["png"], "meal.png", { type: "image/png" });
    await userEvent.upload(screen.getByTestId("photo-input"), file);
    expect(await screen.findByTestId("estimate")).toHaveTextContent("62.7 g carbs");
    expect(api.createMeal).toHaveBeenCalledWith(expect.objectContaining({ photo: file, subjectId: "S001" }));

    const carbs = screen.getByLabelText("Carbohydrates (g)");
    await userEvent.clear(carbs);
    await userEvent.type(carbs, "90");
    await userEvent.click(screen.getByRole("button", { name: /save & confirm/i }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(api.updateMeal).toHaveBeenCalledWith("app-1", expect.objectContaining({ carbs_g: 90 }));
    expect(onChanged).toHaveBeenCalled();
  });

  it("manual entry requires valid carbs and can be planned in the future", async () => {
    const api = mockApi();
    render(<MealDialog {...props} meal={null} api={api} onChanged={vi.fn()} onClose={vi.fn()} />);
    const save = screen.getByRole("button", { name: "Save" });
    expect(save).toBeDisabled();
    await userEvent.selectOptions(screen.getByLabelText("When"), "60");
    await userEvent.type(screen.getByLabelText("Carbohydrates (g)"), "45");
    await userEvent.click(save);
    await waitFor(() =>
      expect(api.createMeal).toHaveBeenCalledWith(
        expect.objectContaining({ carbs_g: 45, ts: "2026-01-30T17:30:00.000Z" }),
      ),
    );
  });

  it("discarding an unconfirmed estimate deletes it", async () => {
    const api = mockApi();
    render(<MealDialog {...props} meal={estimated} api={api} onChanged={vi.fn()} onClose={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Discard" }));
    await waitFor(() => expect(api.deleteMeal).toHaveBeenCalledWith("app-1"));
  });
});
