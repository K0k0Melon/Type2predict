export type Unit = "mgdl" | "mmol";
export const MGDL_PER_MMOLL = 18.016;
export const TARGET_LOW_MGDL = 70;
export const TARGET_HIGH_MGDL = 180;

export const toUnit = (mgdl: number, unit: Unit): number =>
  unit === "mgdl" ? mgdl : mgdl / MGDL_PER_MMOLL;

export const formatGlucose = (mgdl: number, unit: Unit): string =>
  unit === "mgdl" ? `${Math.round(mgdl)}` : (mgdl / MGDL_PER_MMOLL).toFixed(1);

export const unitLabel = (unit: Unit): string => (unit === "mgdl" ? "mg/dL" : "mmol/L");

export function formatLocal(iso: string, tz: string, withDate = true): string {
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: tz,
    weekday: withDate ? "short" : undefined,
    day: withDate ? "numeric" : undefined,
    month: withDate ? "short" : undefined,
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

export const addMinutes = (iso: string, minutes: number): string =>
  new Date(new Date(iso).getTime() + minutes * 60_000).toISOString();
