import { useMemo } from "react"
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, XAxis, YAxis } from "recharts"

import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import type { Point } from "@/lib/api"

const chartConfig = {
  speed: { label: "Prediction", color: "var(--chart-speed)" },
  truth: { label: "Ground truth", color: "var(--chart-truth)" },
} satisfies ChartConfig
const tickFormat = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 })
const tickStyle = { fill: "var(--muted-foreground)" }

type SpeedChartProps = {
  points: Point[]
  activePoint?: Point
  duration?: number
  showTruth: boolean
}

export default function SpeedChart({ points, activePoint, duration, showTruth }: SpeedChartProps) {
  const visible = useMemo(() => {
    const limit = 1000
    // Bound redraw cost and keep the final point, even for long clips.
    if (points.length <= limit) return points
    return Array.from({ length: limit }, (_, index) =>
      points[Math.round(index * (points.length - 1) / (limit - 1))],
    )
  }, [points])

  return (
    <>
      <ul className="chart-legend" aria-label="Speed chart legend">
        <li><span className="prediction-key" aria-hidden="true" />{chartConfig.speed.label}</li>
        {showTruth && <li><span className="truth-key" aria-hidden="true" />{chartConfig.truth.label}</li>}
      </ul>
      <div className="relative">
        <ChartContainer config={chartConfig} className="speed-chart">
          <LineChart data={visible} margin={{ top: 8, right: 16, bottom: 21, left: 2 }} accessibilityLayer>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis
              dataKey="time"
              type="number"
              domain={[0, duration ?? 30]}
              allowDataOverflow
              axisLine={false}
              tickLine={false}
              tickMargin={8}
              tick={tickStyle}
              tickFormatter={tickFormat.format}
              label={{ value: "Time (s)", position: "insideBottom", offset: -14, fill: "var(--muted-foreground)" }}
            />
            <YAxis
              axisLine={false}
              tickLine={false}
              width={53}
              tickMargin={6}
              tick={tickStyle}
              tickFormatter={tickFormat.format}
              domain={[
                (minimum: number) => Math.min(0, Math.floor(minimum)),
                (maximum: number) => Math.max(10, Math.ceil(maximum)),
              ]}
              label={{ value: "Speed (m/s)", angle: -90, position: "insideLeft", fill: "var(--muted-foreground)" }}
            />
            <ChartTooltip content={<ChartTooltipContent labelFormatter={(time) => `${Number(time).toFixed(2)} s`} />} />
            <Line dataKey="speed" stroke="var(--color-speed)" strokeWidth={2.5} isAnimationActive={false} dot={false} />
            {showTruth && (
              <Line dataKey="truth" stroke="var(--color-truth)" strokeDasharray="5 4" strokeWidth={2} isAnimationActive={false} dot={false} />
            )}
            {activePoint && (
              <>
                <ReferenceLine x={activePoint.time} stroke="var(--muted-foreground)" strokeDasharray="4 4" />
                <ReferenceDot x={activePoint.time} y={activePoint.speed} r={4} fill="var(--primary)" stroke="var(--foreground)" />
              </>
            )}
          </LineChart>
        </ChartContainer>
        {!points.length && <p className="chart-empty">Predictions appear here when the model runs.</p>}
      </div>
    </>
  )
}
