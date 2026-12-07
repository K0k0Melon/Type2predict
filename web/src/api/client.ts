import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type SubjectInfo = Schemas["SubjectInfo"];
export type Timeline = Schemas["Timeline"];
export type Forecast = Schemas["ForecastResponse"];
export type Meal = Schemas["Meal"];
export type MealPatch = Schemas["MealPatch"];
export type ModelInfo = Schemas["ModelInfo"];
export type GiClass = Meal["gi_class"];

const client = createClient<paths>({ baseUrl: "" });

function unwrap<T>(res: { data?: T; error?: unknown; response: Response }): T {
  if (res.error !== undefined || res.data === undefined) {
    throw new Error(`API ${res.response.status}: ${JSON.stringify(res.error)}`);
  }
  return res.data;
}

export async function getSubjects(): Promise<SubjectInfo[]> {
  return unwrap(await client.GET("/api/subjects"));
}

export async function getTimeline(subjectId: string, asOf: string): Promise<Timeline> {
  return unwrap(
    await client.GET("/api/timeline", { params: { query: { subject_id: subjectId, as_of: asOf } } }),
  );
}

export async function getForecast(subjectId: string, asOf: string): Promise<Forecast> {
  return unwrap(await client.POST("/api/forecast", { body: { subject_id: subjectId, as_of: asOf } }));
}

export async function getModel(): Promise<ModelInfo | null> {
  return unwrap(await client.GET("/api/models")) ?? null;
}

export interface NewMeal {
  subjectId: string;
  ts: string;
  photo?: File;
  carbs_g?: number;
  gi_class?: GiClass;
}

/** Multipart create: photo-only -> unconfirmed estimate; carbs given -> confirmed entry. */
export async function createMeal(m: NewMeal): Promise<Meal> {
  const fd = new FormData();
  fd.set("subject_id", m.subjectId);
  fd.set("ts", m.ts);
  if (m.photo) fd.set("photo", m.photo);
  if (m.carbs_g !== undefined) fd.set("carbs_g", String(m.carbs_g));
  if (m.gi_class) fd.set("gi_class", m.gi_class);
  const res = await fetch("/api/meals", { method: "POST", body: fd });
  if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`);
  return (await res.json()) as Meal;
}

export async function updateMeal(mealId: string, patch: MealPatch): Promise<Meal> {
  return unwrap(
    await client.PATCH("/api/meals/{meal_id}", { params: { path: { meal_id: mealId } }, body: patch }),
  );
}

export async function deleteMeal(mealId: string): Promise<void> {
  const res = await client.DELETE("/api/meals/{meal_id}", { params: { path: { meal_id: mealId } } });
  if (!res.response.ok) throw new Error(`API ${res.response.status}`);
}

export const photoUrl = (mealId: string) => `/api/meals/${encodeURIComponent(mealId)}/photo`;
