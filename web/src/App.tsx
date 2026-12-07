import { useCallback, useEffect, useState } from "react";
import {
  getForecast,
  getModel,
  getSubjects,
  getTimeline,
  type Forecast,
  type Meal,
  type ModelInfo,
  type SubjectInfo,
  type Timeline,
} from "./api/client";
import { DisclaimerBanner, DisclaimerModal } from "./components/Disclaimer";
import { GlucoseChart } from "./components/GlucoseChart";
import { MealDialog } from "./components/MealDialog";
import { SidePanel } from "./components/SidePanel";
import { addMinutes, formatLocal, type Unit } from "./lib/units";

type Dialog = { meal: Meal | null } | null;

export default function App() {
  const [subjects, setSubjects] = useState<SubjectInfo[]>([]);
  const [subjectId, setSubjectId] = useState<string>("");
  const [asOf, setAsOf] = useState<string>("");
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [unit, setUnit] = useState<Unit>("mgdl");
  const [showActual, setShowActual] = useState(false);
  const [dialog, setDialog] = useState<Dialog>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getSubjects()
      .then((s) => {
        setSubjects(s);
        if (s.length) {
          setSubjectId(s[0].subject_id);
          setAsOf(s[0].default_as_of);
        }
      })
      .catch((e: Error) => setError(e.message));
    getModel().then(setModel).catch(() => setModel(null));
  }, []);

  const subject = subjects.find((s) => s.subject_id === subjectId);
  const tz = subject?.tz ?? "UTC";

  const refresh = useCallback(async () => {
    if (!subjectId || !asOf) return;
    try {
      const [tl, fc] = await Promise.all([getTimeline(subjectId, asOf), getForecast(subjectId, asOf)]);
      setTimeline(tl);
      setForecast(fc);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [subjectId, asOf]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- data fetch on input change
    void refresh();
  }, [refresh]);

  const shift = (min: number) => {
    if (!subject) return;
    const next = addMinutes(asOf, min);
    const lo = addMinutes(subject.data_start, 24 * 60);
    if (next < lo || next > subject.data_end) return;
    setAsOf(next);
  };

  return (
    <div className="app">
      <DisclaimerModal />
      <header>
        <h1>Type2predict</h1>
        <span className="tag">educational glucose forecast</span>
      </header>
      <DisclaimerBanner />

      <div className="controls" role="toolbar" aria-label="Controls">
        <label>
          Person (synthetic)
          <select
            value={subjectId}
            onChange={(e) => {
              const s = subjects.find((x) => x.subject_id === e.target.value);
              setSubjectId(e.target.value);
              if (s) setAsOf(s.default_as_of);
            }}
          >
            {subjects.map((s) => (
              <option key={s.subject_id} value={s.subject_id}>
                {s.subject_id} ({s.meds_profile === "none" ? "no meds" : s.meds_profile})
              </option>
            ))}
          </select>
        </label>
        <div className="asof" aria-label="Replay time">
          <button onClick={() => shift(-360)}>-6 h</button>
          <button onClick={() => shift(-60)}>-1 h</button>
          <span className="now" data-testid="as-of">
            "Now": {asOf ? formatLocal(asOf, tz) : "-"}
          </span>
          <button onClick={() => shift(60)}>+1 h</button>
          <button onClick={() => shift(360)}>+6 h</button>
        </div>
        <label className="check">
          <input type="checkbox" checked={showActual} onChange={(e) => setShowActual(e.target.checked)} />
          Show what actually happened
        </label>
        <div className="seg" role="group" aria-label="Glucose units">
          <button aria-pressed={unit === "mgdl"} onClick={() => setUnit("mgdl")}>mg/dL</button>
          <button aria-pressed={unit === "mmol"} onClick={() => setUnit("mmol")}>mmol/L</button>
        </div>
        <button className="primary" onClick={() => setDialog({ meal: null })} disabled={!subjectId}>
          Log meal
        </button>
      </div>

      {error && <p role="alert" className="error">Could not reach the local API: {error}</p>}

      <main>
        <div className="chart-wrap">
          {timeline && (
            <GlucoseChart
              timeline={timeline}
              forecast={forecast}
              unit={unit}
              tz={tz}
              showActual={showActual}
              onMealClick={(m) => setDialog({ meal: m })}
            />
          )}
          <p className="muted small">
            Solid blue: CGM history. Dashed orange: median forecast; shaded: 80% range. Pins: meals (hollow =
            unconfirmed photo estimate; click to edit). Gray bars: steps. Synthetic data is replayed: use the
            buttons to move "now".
          </p>
        </div>
        <SidePanel timeline={timeline} forecast={forecast} model={model} unit={unit} tz={tz} />
      </main>

      {dialog && subjectId && (
        <MealDialog
          subjectId={subjectId}
          asOf={asOf}
          tz={tz}
          meal={dialog.meal}
          onClose={() => setDialog(null)}
          onChanged={() => void refresh()}
        />
      )}
      <footer className="muted small">
        Type2predict is educational software, not a medical device. It does not provide diagnosis,
        treatment or dosing advice and does not alert on low or high glucose.
      </footer>
    </div>
  );
}
