import {useState, type ReactNode} from 'react';
import {Bar, Slider, Widget} from './Widget';
import styles from './widgets.module.css';

type Case = {id: string; option: string; distance: number; resolved: boolean};

const OPTIONS = ['billing', 'support', 'account'];
const CASES: Case[] = [
  {id: 'case-104', option: 'support', distance: 0.04, resolved: true},
  {id: 'case-097', option: 'billing', distance: 0.06, resolved: false},
  {id: 'case-081', option: 'support', distance: 0.09, resolved: true},
  {id: 'case-066', option: 'billing', distance: 0.11, resolved: true},
  {id: 'case-052', option: 'account', distance: 0.13, resolved: true},
  {id: 'case-040', option: 'support', distance: 0.18, resolved: false},
  {id: 'case-023', option: 'billing', distance: 0.21, resolved: false},
];

export default function OutcomeMemory(): ReactNode {
  const [cases, setCases] = useState(CASES);
  const [k, setK] = useState(3);
  const [support, setSupport] = useState(2);
  const summary = OPTIONS.map((option) => {
    const near = cases.filter((c) => c.option === option).slice(0, k);
    const mean = near.filter((c) => c.resolved).length / near.length;
    return {option, near, mean, supported: near.length >= support};
  });
  const supported = summary.filter((row) => row.supported);
  // Ties keep option order, as DecideBatch does.
  const pick = supported.length ? supported.reduce((best, row) => (row.mean > best.mean ? row : best)) : undefined;
  return (
    <Widget
      product="hyperplane"
      title="Change what happened and see the pick move"
      note="Illustrative: authored cases near one new ticket, averaged the way OutcomeService does with goal maximize.">
      <div className={styles.split}>
        <fieldset className={styles.cases}>
          <legend>Nearest past cases. Tick the ones that were resolved.</legend>
          {cases.map((item) => {
            const used = summary.some((row) => row.near.includes(item));
            return (
              <label key={item.id} className={used ? undefined : styles.unused}>
                <input
                  type="checkbox"
                  checked={item.resolved}
                  onChange={() =>
                    setCases(cases.map((c) => (c.id === item.id ? {...c, resolved: !c.resolved} : c)))
                  }
                />
                <code>{item.id}</code> {item.option}
                <span>
                  {item.distance.toFixed(2)}
                  {used ? '' : ', beyond k'}
                </span>
              </label>
            );
          })}
        </fieldset>
        <div>
          <p className={styles.verdict} aria-live="polite">
            {pick ? pick.option : 'no answer'}
            <span>{pick ? `evidence ${pick.near.map((c) => c.id).join(', ')}` : 'no option has enough cases'}</span>
          </p>
          {summary.map((row) => (
            <Bar
              key={row.option}
              label={row.option}
              value={row.supported ? row.mean : 0}
              text={row.supported ? `${row.mean.toFixed(2)} of ${row.near.length}` : `only ${row.near.length}`}
              tone={row.supported ? 'accent' : 'muted'}
              picked={row === pick}
            />
          ))}
          <div className={styles.controls}>
            <Slider label="Cases per option (k)" min={1} max={3} step={1} value={k} text={String(k)} onChange={setK} />
            <Slider
              label="Minimum support"
              min={1}
              max={3}
              step={1}
              value={support}
              text={String(support)}
              onChange={setSupport}
            />
          </div>
        </div>
      </div>
    </Widget>
  );
}
