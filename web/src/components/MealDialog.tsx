import { useState } from "react";
import {
  createMeal,
  deleteMeal,
  photoUrl,
  updateMeal,
  type GiClass,
  type Meal,
} from "../api/client";
import { addMinutes, formatLocal } from "../lib/units";

export interface MealApi {
  createMeal: typeof createMeal;
  updateMeal: typeof updateMeal;
  deleteMeal: typeof deleteMeal;
}

const defaultApi: MealApi = { createMeal, updateMeal, deleteMeal };

interface Props {
  subjectId: string;
  asOf: string;
  tz: string;
  meal: Meal | null; // null = new meal
  onClose: () => void;
  onChanged: () => void;
  api?: MealApi;
}

const OFFSETS = [
  { label: "1 h ago", min: -60 },
  { label: "30 min ago", min: -30 },
  { label: "Now", min: 0 },
  { label: "In 30 min (planned)", min: 30 },
  { label: "In 1 h (planned)", min: 60 },
  { label: "In 2 h (planned)", min: 120 },
];

interface Form {
  carbs_g: string;
  protein_g: string;
  fat_g: string;
  fiber_g: string;
  gi_class: GiClass;
}

const toForm = (m: Meal): Form => ({
  carbs_g: String(m.carbs_g),
  protein_g: String(m.protein_g),
  fat_g: String(m.fat_g),
  fiber_g: String(m.fiber_g),
  gi_class: m.gi_class,
});

const emptyForm: Form = { carbs_g: "", protein_g: "0", fat_g: "0", fiber_g: "0", gi_class: "medium" };

export function MealDialog({ subjectId, asOf, tz, meal: initial, onClose, onChanged, api = defaultApi }: Props) {
  const [meal, setMeal] = useState<Meal | null>(initial);
  const [form, setForm] = useState<Form>(initial ? toForm(initial) : emptyForm);
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const ts = meal ? meal.ts : addMinutes(asOf, offset);
  const carbs = Number(form.carbs_g);
  const carbsValid = form.carbs_g.trim() !== "" && Number.isFinite(carbs) && carbs >= 0 && carbs <= 500;

  async function run(fn: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const onPhoto = (file: File) =>
    run(async () => {
      const created = await api.createMeal({ subjectId, ts, photo: file });
      setMeal(created);
      setForm(toForm(created));
      onChanged();
    });

  const onSave = () =>
    run(async () => {
      const fields = {
        carbs_g: carbs,
        protein_g: Number(form.protein_g) || 0,
        fat_g: Number(form.fat_g) || 0,
        fiber_g: Number(form.fiber_g) || 0,
        gi_class: form.gi_class,
      };
      if (meal) {
        await api.updateMeal(meal.meal_id, fields);
      } else {
        await api.createMeal({ subjectId, ts, carbs_g: carbs, gi_class: form.gi_class });
      }
      onChanged();
      onClose();
    });

  const onDelete = () =>
    run(async () => {
      if (meal) await api.deleteMeal(meal.meal_id);
      onChanged();
      onClose();
    });

  const est = meal?.estimate;
  const field = (key: keyof Omit<Form, "gi_class">, label: string, max: number) => (
    <label>
      {label}
      <input
        type="number"
        min={0}
        max={max}
        step="1"
        inputMode="decimal"
        value={form[key]}
        onChange={(e) => setForm({ ...form, [key]: e.target.value })}
      />
    </label>
  );

  return (
    <div className="modal-backdrop">
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="meal-title">
        <h2 id="meal-title">{initial ? "Edit meal" : meal ? "Check the estimate" : "Log a meal"}</h2>

        {!meal && (
          <label>
            When
            <select value={offset} onChange={(e) => setOffset(Number(e.target.value))}>
              {OFFSETS.map((o) => (
                <option key={o.min} value={o.min}>
                  {o.label} - {formatLocal(addMinutes(asOf, o.min), tz, false)}
                </option>
              ))}
            </select>
          </label>
        )}
        {meal && <p className="muted">{formatLocal(meal.ts, tz)} - {meal.origin === "dataset" ? "from dataset" : "logged in app"}</p>}

        {!meal && (
          <div className="photo-drop">
            <label className="button">
              Upload or take a meal photo
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                capture="environment"
                data-testid="photo-input"
                hidden
                onChange={(e) => e.target.files?.[0] && onPhoto(e.target.files[0])}
              />
            </label>
            <span className="muted"> or enter carbs below</span>
          </div>
        )}

        {meal?.has_photo && <img className="meal-photo" src={photoUrl(meal.meal_id)} alt="Meal photo" />}

        {est && (
          <div className="estimate" data-testid="estimate">
            <strong>Photo estimate:</strong> {est.carbs_g} g carbs (likely {est.carbs_low_g}-{est.carbs_high_g} g),
            confidence {Math.round(est.confidence * 100)}%
            {est.items.length > 0 && <div className="muted">Items: {est.items.join(", ")}</div>}
            {est.notes && <div className="muted">{est.notes}</div>}
            {!meal?.confirmed && <div>Please check and edit the values, then save to confirm.</div>}
          </div>
        )}

        <div className="form-grid">
          {field("carbs_g", "Carbohydrates (g)", 500)}
          {field("protein_g", "Protein (g)", 300)}
          {field("fat_g", "Fat (g)", 300)}
          {field("fiber_g", "Fiber (g)", 150)}
          <label>
            How fast are the carbs absorbed?
            <select value={form.gi_class} onChange={(e) => setForm({ ...form, gi_class: e.target.value as GiClass })}>
              <option value="low">Slow (low GI)</option>
              <option value="medium">Medium</option>
              <option value="high">Fast (high GI)</option>
            </select>
          </label>
        </div>

        {error && <p role="alert" className="error">{error}</p>}

        <div className="actions">
          {meal && (
            <button className="danger" disabled={busy} onClick={onDelete}>
              {meal.confirmed ? "Delete meal" : "Discard"}
            </button>
          )}
          <span className="spacer" />
          <button disabled={busy} onClick={onClose}>
            Cancel
          </button>
          <button className="primary" disabled={busy || !carbsValid} onClick={onSave}>
            {meal ? "Save & confirm" : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
}
