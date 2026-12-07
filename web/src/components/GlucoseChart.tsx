import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { BarChart, LineChart, ScatterChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { BarSeriesOption, LineSeriesOption, ScatterSeriesOption } from "echarts/charts";
import type { Forecast, Meal, Timeline } from "../api/client";
import { COLORS } from "../lib/colors";
import {
  TARGET_HIGH_MGDL,
  TARGET_LOW_MGDL,
  formatLocal,
  toUnit,
  unitLabel,
  type Unit,
} from "../lib/units";

interface Props {
  timeline: Timeline;
  forecast: Forecast | null;
  unit: Unit;
  tz: string;
  showActual: boolean;
  onMealClick: (meal: Meal) => void;
}

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);

type SeriesOption = LineSeriesOption | BarSeriesOption | ScatterSeriesOption;

const GAP_MS = 20 * 60_000;

/** Insert nulls where readings are > 20 min apart so gaps are drawn as gaps. */
function withGaps(points: { ts: string; value: number }[], unit: Unit): (number | null)[][] {
  const out: (number | null)[][] = [];
  let prev: number | null = null;
  for (const p of points) {
    const t = new Date(p.ts).getTime();
    if (prev !== null && t - prev > GAP_MS) out.push([prev + 1, null]);
    out.push([t, toUnit(p.value, unit)]);
    prev = t;
  }
  return out;
}

export function buildOption(p: Omit<Props, "onMealClick">): echarts.EChartsCoreOption {
  const { timeline, forecast, unit, tz, showActual } = p;
  const asOf = new Date(timeline.as_of).getTime();
  const fc = forecast?.available ? forecast : null;
  const times = fc ? fc.times.map((t) => new Date(t).getTime()) : [];
  const u = (v: number) => toUnit(v, unit);
  const yMax = unit === "mgdl" ? 350 : 19.5;
  const yMin = unit === "mgdl" ? 40 : 2.2;
  const mealY = unit === "mgdl" ? 50 : 2.8;
  const xMin = asOf - 24 * 3600_000;
  const xMax = asOf + 6 * 3600_000;

  const series: SeriesOption[] = [
    {
      name: "Glucose (CGM)",
      type: "line",
      data: withGaps(timeline.cgm, unit),
      showSymbol: false,
      lineStyle: { width: 2, color: COLORS.glucose },
      itemStyle: { color: COLORS.glucose },
      connectNulls: false,
      markArea: {
        silent: true,
        itemStyle: { color: COLORS.targetBand },
        data: [[{ yAxis: u(TARGET_LOW_MGDL) }, { yAxis: u(TARGET_HIGH_MGDL) }]],
        label: { show: true, position: "insideTopLeft", color: COLORS.textSecondary,
                 formatter: "target range" },
      },
      markLine: {
        silent: true,
        symbol: "none",
        lineStyle: { color: COLORS.text, type: "solid", width: 1 },
        label: { formatter: "now", color: COLORS.text },
        data: [{ xAxis: asOf }],
      },
    },
  ];
  if (fc) {
    series.push(
      {
        name: "band-lower",
        type: "line",
        data: times.map((t, i) => [t, u(fc.p10[i])]),
        stack: "band",
        symbol: "none",
        lineStyle: { opacity: 0 },
        tooltip: { show: false },
        silent: true,
      },
      {
        name: "80% range",
        type: "line",
        data: times.map((t, i) => [t, u(fc.p90[i]) - u(fc.p10[i])]),
        stack: "band",
        symbol: "none",
        lineStyle: { opacity: 0 },
        areaStyle: { color: COLORS.forecastBand },
        itemStyle: { color: COLORS.forecastBand },
        tooltip: { show: false },
        silent: true,
      },
      {
        name: "Forecast (median)",
        type: "line",
        data: [[asOf, timeline.cgm.length ? u(timeline.cgm[timeline.cgm.length - 1].value) : null],
               ...times.map((t, i) => [t, u(fc.p50[i])])],
        showSymbol: false,
        lineStyle: { width: 2, type: "dashed", color: COLORS.forecast },
        itemStyle: { color: COLORS.forecast },
      },
    );
  }
  if (showActual) {
    series.push({
      name: "What actually happened",
      type: "line",
      data: withGaps(timeline.actual_future, unit),
      showSymbol: false,
      lineStyle: { width: 2, type: "dotted", color: COLORS.actual },
      itemStyle: { color: COLORS.actual },
    });
  }
  series.push(
    {
      name: "Meals",
      type: "scatter",
      data: timeline.meals.map((m) => ({
        value: [new Date(m.ts).getTime(), mealY],
        meal: m,
        itemStyle: m.confirmed
          ? { color: COLORS.meal, borderColor: "#fff", borderWidth: 2 }
          : { color: "#fff", borderColor: COLORS.meal, borderWidth: 2 },
      })),
      symbol: "pin",
      symbolSize: 26,
      itemStyle: { color: COLORS.meal },
      cursor: "pointer",
      label: {
        show: true,
        position: "top",
        color: COLORS.text,
        formatter: (x: unknown) => `${Math.round((x as { data: { meal: Meal } }).data.meal.carbs_g)}g`,
      },
      tooltip: {
        trigger: "item",
        formatter: (x: unknown) => {
          const m = (x as { data: { meal: Meal } }).data.meal;
          const range = m.confirmed ? "" : ` (${Math.round(m.carbs_low_g)}-${Math.round(m.carbs_high_g)} g)`;
          return `${formatLocal(m.ts, tz)}<br/>${m.carbs_g} g carbs${range}<br/>` +
            `${m.confirmed ? "confirmed" : "unconfirmed estimate"} - click to edit`;
        },
      },
      z: 5,
    },
    {
      name: "Steps",
      type: "bar",
      xAxisIndex: 1,
      yAxisIndex: 1,
      data: timeline.activity.map((a) => [new Date(a.ts).getTime() - 7.5 * 60_000, a.value]),
      itemStyle: { color: COLORS.steps, borderRadius: [2, 2, 0, 0] },
      barMaxWidth: 6,
    },
  );

  return {
    animation: false,
    textStyle: { color: COLORS.text },
    legend: {
      top: 0,
      data: ["Glucose (CGM)", "Forecast (median)", "80% range",
             ...(showActual ? ["What actually happened"] : []), "Meals", "Steps"],
      textStyle: { color: COLORS.text },
    },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", link: [{ xAxisIndex: "all" }] },
      valueFormatter: (v: unknown) => (typeof v === "number" ? v.toFixed(unit === "mgdl" ? 0 : 1) : ""),
    },
    axisPointer: { link: [{ xAxisIndex: "all" }] },
    grid: [
      { left: 56, right: 24, top: 40, height: "58%" },
      { left: 56, right: 24, top: "76%", height: "14%" },
    ],
    xAxis: [0, 1].map((i) => ({
      type: "time",
      gridIndex: i,
      min: xMin,
      max: xMax,
      axisLabel: {
        show: i === 1,
        color: COLORS.textSecondary,
        formatter: (v: number) => formatLocal(new Date(v).toISOString(), tz, false),
      },
      axisLine: { lineStyle: { color: COLORS.grid } },
      splitLine: { show: false },
    })),
    yAxis: [
      {
        type: "value",
        gridIndex: 0,
        min: yMin,
        max: yMax,
        name: unitLabel(unit),
        nameTextStyle: { color: COLORS.textSecondary },
        axisLabel: { color: COLORS.textSecondary },
        splitLine: { lineStyle: { color: COLORS.grid } },
      },
      {
        type: "value",
        gridIndex: 1,
        name: "steps / 15 min",
        nameTextStyle: { color: COLORS.textSecondary },
        axisLabel: { color: COLORS.textSecondary },
        splitNumber: 2,
        splitLine: { lineStyle: { color: COLORS.grid } },
      },
    ],
    series,
  };
}

export function GlucoseChart(props: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const onMealClick = useRef(props.onMealClick);
  useEffect(() => {
    onMealClick.current = props.onMealClick;
  });

  useEffect(() => {
    if (!ref.current) return;
    const c = echarts.init(ref.current);
    chart.current = c;
    c.on("click", (e) => {
      const d = e.data as { meal?: Meal } | undefined;
      if (e.seriesName === "Meals" && d?.meal) onMealClick.current(d.meal);
    });
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      c.dispose();
    };
  }, []);

  const { timeline, forecast, unit, tz, showActual } = props;
  useEffect(() => {
    chart.current?.setOption(buildOption({ timeline, forecast, unit, tz, showActual }), true);
  }, [timeline, forecast, unit, tz, showActual]);

  return (
    <div
      ref={ref}
      className="chart"
      data-testid="glucose-chart"
      role="img"
      aria-label="Glucose history for the last 24 hours, 6-hour forecast with 80% range, meals and steps"
    />
  );
}
