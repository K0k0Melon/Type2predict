import type { Forecast, ModelInfo, Timeline } from "../api/client";
import { formatGlucose, formatLocal, unitLabel, type Unit } from "../lib/units";

interface Props {
  timeline: Timeline | null;
  forecast: Forecast | null;
  model: ModelInfo | null;
  unit: Unit;
  tz: string;
}

const HORIZONS = [
  { label: "+1 h", step: 4 },
  { label: "+2 h", step: 8 },
  { label: "+3 h", step: 12 },
  { label: "+6 h", step: 24 },
];

export function SidePanel({ timeline, forecast, model, unit, tz }: Props) {
  const last = timeline?.cgm.at(-1);
  const ul = unitLabel(unit);
  return (
    <aside className="side" aria-label="Forecast summary">
      <section>
        <h3>Latest reading</h3>
        {last ? (
          <p className="big">
            {formatGlucose(last.value, unit)} <small>{ul}</small>
            <br />
            <small>at {formatLocal(last.ts, tz)}</small>
          </p>
        ) : (
          <p>No recent readings.</p>
        )}
      </section>
      <section>
        <h3>Estimated range (educational)</h3>
        {forecast?.available ? (
          <table className="fc-table" data-testid="forecast-table">
            <thead>
              <tr>
                <th>When</th>
                <th>Median</th>
                <th>80% range</th>
              </tr>
            </thead>
            <tbody>
              {HORIZONS.map(({ label, step }) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td data-testid={`p50-${step}`}>{formatGlucose(forecast.p50[step - 1], unit)}</td>
                  <td>
                    {formatGlucose(forecast.p10[step - 1], unit)}-{formatGlucose(forecast.p90[step - 1], unit)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="muted" data-testid="forecast-unavailable">
            No forecast: {forecast?.reason ?? "loading..."}
          </p>
        )}
        <p className="muted small">Values in {ul}. About 8 in 10 outcomes should fall inside the range.</p>
      </section>
      {forecast && (
        <section>
          <h3>Context</h3>
          <ul className="plain">
            {forecast.carbs_on_board_g != null && (
              <li>Carbs still being absorbed: ~{Math.round(forecast.carbs_on_board_g)} g</li>
            )}
            {forecast.last_reading_age_min != null && (
              <li>Last reading: {Math.round(forecast.last_reading_age_min)} min before "now"</li>
            )}
          </ul>
          {forecast.warnings.length > 0 && (
            <ul className="warnings" aria-label="Warnings">
              {forecast.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
        </section>
      )}
      <section className="muted small">
        <h3>Model</h3>
        {model ? (
          <p>
            {model.kind} - {model.version}
          </p>
        ) : (
          <p>No model loaded.</p>
        )}
        <p>Data stays on this computer. Not a medical device.</p>
      </section>
    </aside>
  );
}
