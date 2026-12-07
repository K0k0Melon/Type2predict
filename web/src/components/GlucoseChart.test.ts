import { describe, expect, it } from "vitest";
import type { Forecast, Timeline } from "../api/client";
import { buildOption } from "./GlucoseChart";

const timeline: Timeline = {
  subject_id: "S001",
  as_of: "2026-01-30T16:30:00Z",
  cgm: [
    { ts: "2026-01-30T15:00:00Z", value: 150 },
    { ts: "2026-01-30T15:15:00Z", value: 152 },
    { ts: "2026-01-30T16:15:00Z", value: 160 },
  ],
  actual_future: [{ ts: "2026-01-30T16:45:00Z", value: 165 }],
  activity: [{ ts: "2026-01-30T16:00:00Z", value: 900 }],
  meals: [],
};

const series = (o: ReturnType<typeof buildOption>) => o.series as { name: string; data: unknown[] }[];

describe("buildOption", () => {
  it("breaks the CGM line at gaps and omits forecast when unavailable", () => {
    const fc = { available: false } as Forecast;
    const s = series(buildOption({ timeline, forecast: fc, unit: "mgdl", tz: "UTC", showActual: false }));
    const cgm = s.find((x) => x.name === "Glucose (CGM)")!;
    expect(cgm.data).toHaveLength(4); // 3 readings + 1 null gap marker
    expect(s.some((x) => x.name === "Forecast (median)")).toBe(false);
    expect(s.some((x) => x.name === "What actually happened")).toBe(false);
  });

  it("draws the band as p10 + (p90 - p10) in the chosen unit", () => {
    const fc = {
      available: true,
      times: ["2026-01-30T16:45:00Z"],
      p10: [126.112],
      p50: [144.128],
      p90: [162.144],
    } as Forecast;
    const s = series(buildOption({ timeline, forecast: fc, unit: "mmol", tz: "UTC", showActual: true }));
    const lower = s.find((x) => x.name === "band-lower")!.data[0] as number[];
    const width = s.find((x) => x.name === "80% range")!.data[0] as number[];
    expect(lower[1]).toBeCloseTo(7.0, 2);
    expect(width[1]).toBeCloseTo(2.0, 2);
    expect(s.some((x) => x.name === "What actually happened")).toBe(true);
  });
});
