import {useMemo, useState, type PointerEvent, type ReactNode} from 'react';
import {decide, percent} from './scoring';
import {Bar, Slider, Widget} from './Widget';
import styles from './widgets.module.css';

const LABELS = ['billing', 'support'];
const OPTIONS = [
  [1, 0],
  [0, 1],
];
const SIZE = 320;
const PAD = 26;
const SPAN = SIZE - 2 * PAD;
const px = (x: number) => PAD + x * SPAN;
const py = (y: number) => SIZE - PAD - y * SPAN;
const clamp = (x: number) => Math.min(1, Math.max(0.02, x));

/** The heuristic normalizes the state, so its answer depends only on the angle. */
function abstentionWedge(threshold: number): string | null {
  const open: number[] = [];
  for (let step = 0; step <= 900; step++) {
    const angle = (step / 900) * (Math.PI / 2);
    if (decide([Math.cos(angle), Math.sin(angle)], OPTIONS, threshold).answer === null) open.push(angle);
  }
  if (!open.length) return null;
  const edge = (angle: number) => {
    const scale = 1 / Math.max(Math.cos(angle), Math.sin(angle));
    return `${px(Math.cos(angle) * scale)},${py(Math.sin(angle) * scale)}`;
  };
  return `${px(0)},${py(0)} ${edge(open[0])} ${px(1)},${py(1)} ${edge(open[open.length - 1])}`;
}

export default function DecisionField(): ReactNode {
  const [state, setState] = useState([0.84, 0.46]);
  const [threshold, setThreshold] = useState(0.8);
  const {probabilities, none, confidence, answer} = decide(state, OPTIONS, threshold);
  const wedge = useMemo(() => abstentionWedge(threshold), [threshold]);

  function drag(event: PointerEvent<SVGSVGElement>) {
    if (event.type === 'pointerdown') event.currentTarget.setPointerCapture(event.pointerId);
    else if (!event.buttons) return;
    const box = event.currentTarget.getBoundingClientRect();
    const scale = SIZE / box.width;
    setState([
      clamp(((event.clientX - box.left) * scale - PAD) / SPAN),
      clamp((SIZE - PAD - (event.clientY - box.top) * scale) / SPAN),
    ]);
  }

  return (
    <Widget
      product="hyperplane"
      title="Drag the ticket across the boundary"
      note="Illustrative: two hand-written coordinates, scored with the heuristic head's formula. The probabilities are uncalibrated.">
      <div className={styles.split}>
        <svg
          viewBox={`0 0 ${SIZE} ${SIZE}`}
          className={styles.plot}
          role="img"
          aria-label={`Ticket at billing evidence ${state[0].toFixed(2)}, support evidence ${state[1].toFixed(2)}. Use the sliders to move it.`}
          onPointerDown={drag}
          onPointerMove={drag}>
          <polygon points={`${px(0)},${py(0)} ${px(1)},${py(0)} ${px(1)},${py(1)}`} className={styles.sideA} />
          <polygon points={`${px(0)},${py(0)} ${px(0)},${py(1)} ${px(1)},${py(1)}`} className={styles.sideB} />
          {wedge && <polygon points={wedge} className={styles.wedge} />}
          <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} className={styles.boundary} />
          <path d={`M${px(0)} ${py(1)}V${py(0)}H${px(1)}`} className={styles.axis} />
          <text x={px(1)} y={SIZE - 7} textAnchor="end">
            billing evidence
          </text>
          <text x={11} y={py(1)} textAnchor="end" transform={`rotate(-90 11 ${py(1)})`}>
            support evidence
          </text>
          <circle cx={px(1)} cy={py(0)} r="5" className={styles.option} />
          <circle cx={px(0)} cy={py(1)} r="5" className={styles.option} />
          <text x={px(1) - 8} y={py(0) - 11} textAnchor="end" className={styles.strong}>
            billing
          </text>
          <text x={px(0) + 11} y={py(1) + 5} className={styles.strong}>
            support
          </text>
          {wedge && (
            <text x={px(0.97)} y={py(0.8)} textAnchor="end" className={styles.strong}>
              none
            </text>
          )}
          <line x1={px(0)} y1={py(0)} x2={px(state[0])} y2={py(state[1])} className={styles.ray} />
          <circle cx={px(state[0])} cy={py(state[1])} r="9" className={styles.state} />
        </svg>
        <div>
          <p className={styles.verdict} aria-live="polite">
            {answer === null ? 'none' : LABELS[answer]}
            <span>
              {answer !== null
                ? `clears the ${percent(threshold)} threshold`
                : none >= confidence
                  ? 'none scored highest'
                  : `${percent(confidence)} is below the threshold`}
            </span>
          </p>
          {LABELS.map((label, i) => (
            <Bar key={label} label={label} value={probabilities[i]} text={percent(probabilities[i])} picked={answer === i} />
          ))}
          <Bar label="none" value={none} text={percent(none)} tone="muted" picked={answer === null} />
          <div className={styles.controls}>
            <Slider label="Threshold" value={threshold} text={percent(threshold)} onChange={setThreshold} />
            <Slider
              label="Billing evidence"
              min={0.02}
              value={state[0]}
              text={state[0].toFixed(2)}
              onChange={(x) => setState([x, state[1]])}
            />
            <Slider
              label="Support evidence"
              min={0.02}
              value={state[1]}
              text={state[1].toFixed(2)}
              onChange={(y) => setState([state[0], y])}
            />
          </div>
        </div>
      </div>
    </Widget>
  );
}
