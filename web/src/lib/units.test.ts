import { describe, expect, it } from "vitest";
import { addMinutes, formatGlucose, toUnit, unitLabel } from "./units";

describe("units", () => {
  it("converts and formats glucose", () => {
    expect(formatGlucose(180.2, "mgdl")).toBe("180");
    expect(formatGlucose(180.16, "mmol")).toBe("10.0");
    expect(toUnit(90.08, "mmol")).toBeCloseTo(5.0, 2);
    expect(unitLabel("mmol")).toBe("mmol/L");
  });
  it("adds minutes to ISO timestamps", () => {
    expect(addMinutes("2026-01-30T16:30:00Z", 90)).toBe("2026-01-30T18:00:00.000Z");
  });
});
