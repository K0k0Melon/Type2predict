import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Forecast } from "../api/client";
import { SidePanel } from "./SidePanel";

const base: Forecast = {
  subject_id: "S001",
  as_of: "2026-01-30T16:30:00Z",
  available: true,
  reason: null,
  times: [],
  p10: Array.from({ length: 24 }, (_, i) => 120 + i),
  p50: Array.from({ length: 24 }, (_, i) => 140 + i),
  p90: Array.from({ length: 24 }, (_, i) => 160 + i),
  coverage_target: 0.8,
  model_name: "phase1",
  model_version: "v1",
  carbs_on_board_g: 12.4,
  last_reading_age_min: 9,
  warnings: ["Little activity data"],
  disclaimer: "x",
};

describe("SidePanel", () => {
  it("shows medians and ranges in the selected unit", () => {
    render(<SidePanel timeline={null} forecast={base} model={null} unit="mgdl" tz="UTC" />);
    expect(screen.getByTestId("p50-8")).toHaveTextContent("147");
    expect(screen.getByText("Little activity data")).toBeInTheDocument();
    expect(screen.getByText(/not a medical device/i)).toBeInTheDocument();
  });

  it("explains why no forecast is shown", () => {
    const fc = { ...base, available: false, reason: "Last glucose reading is 90 min old", p50: [] };
    render(<SidePanel timeline={null} forecast={fc} model={null} unit="mmol" tz="UTC" />);
    expect(screen.getByTestId("forecast-unavailable")).toHaveTextContent("90 min old");
    expect(screen.queryByTestId("forecast-table")).not.toBeInTheDocument();
  });
});
