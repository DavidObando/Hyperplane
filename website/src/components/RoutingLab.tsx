import {useState, type ReactNode} from 'react';
import {choiceConfidence, decide, percent, softmax} from './scoring';
import {Bar, Slider, Widget} from './Widget';
import styles from './widgets.module.css';

// Mirrors samples/Dispatch/Program.cs: the same keyword features, scripted Cider logits and reuse rule.
const ROUTES = ['billing', 'support', 'account'];
const BASIS = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const TERMS = [/charge|refund|payment|invoice|billed/i, /api|webhook|error|outage|down/i, /password|account|log in/i];
const SCRIPTED: Record<string, number> = {billing: 1, support: 4, account: 0};
const TICKETS = {
  'Duplicate charge': 'I was charged twice on invoice #912. Please refund the duplicate charge.',
  'Mixed signals': 'The payment webhook returns an API error after a duplicate charge.',
  'Locked out': 'I cannot log in to my account after a password reset.',
};

type Case = {id: string; key: string; route: string; resolved: boolean};
type Trace = {
  key: string;
  route: string;
  source: 'vector' | 'cider' | 'memory';
  shortlist: {route: string; probability: number}[];
  none: number;
  confidence: number;
  fallback?: number;
  evidence?: string;
};

function route(text: string, threshold: number, memory: Case[]): Trace {
  let state = TERMS.map((term) => Number(term.test(text)));
  if (!state.some(Boolean)) state = [1, 1, 1];
  const key = state.join('');
  const choice = decide(state, BASIS, threshold);
  const shortlist = ROUTES.map((name, i) => ({route: name, probability: choice.probabilities[i]}))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 2);
  const base = {key, shortlist, none: choice.none, confidence: choice.confidence};

  const seen = ROUTES.map((name) => {
    const near = memory.filter((c) => c.key === key && c.route === name).slice(0, 4);
    return {name, near, mean: near.length ? near.filter((c) => c.resolved).length / near.length : -1};
  }).sort((a, b) => b.mean - a.mean);
  if (seen[0].mean >= 0.75 && seen[0].mean > seen[1].mean) {
    return {...base, route: seen[0].name, source: 'memory', evidence: seen[0].near[0].id};
  }
  if (choice.answer !== null) return {...base, route: ROUTES[choice.answer], source: 'vector'};
  const ranked = [...shortlist].sort((a, b) => SCRIPTED[b.route] - SCRIPTED[a.route]);
  const fallback = choiceConfidence(softmax(ranked.map((item) => SCRIPTED[item.route])));
  return {...base, route: ranked[0].route, source: 'cider', fallback};
}

export default function RoutingLab(): ReactNode {
  const [text, setText] = useState(TICKETS['Mixed signals']);
  const [threshold, setThreshold] = useState(0.8);
  const [memory, setMemory] = useState<Case[]>([]);
  const trace = route(text, threshold, memory);
  const latest = memory[memory.length - 1];

  return (
    <Widget
      product="hyperplane"
      title="Route a ticket, then tell it how that went"
      note={
        <>
          Illustrative: keyword features and scripted model scores, as in the no-download mode of the Dispatch sample. The
          vector arithmetic is the heuristic head&rsquo;s.
        </>
      }>
      <div className={styles.split}>
        <div>
          <label className={styles.field}>
            Ticket
            <textarea rows={3} maxLength={512} value={text} onChange={(event) => setText(event.target.value)} />
          </label>
          <div className={styles.buttons}>
            {Object.entries(TICKETS).map(([name, ticket]) => (
              <button key={name} type="button" aria-pressed={ticket === text} onClick={() => setText(ticket)}>
                {name}
              </button>
            ))}
          </div>
          <div className={styles.controls}>
            <Slider label="Escalate below" value={threshold} text={percent(threshold)} onChange={setThreshold} />
          </div>
          <div className={styles.buttons}>
            <span>Did {trace.route} resolve it?</span>
            {[true, false].map((resolved) => (
              <button
                key={String(resolved)}
                type="button"
                onClick={() =>
                  setMemory([
                    ...memory,
                    {id: `case-${String(memory.length + 1).padStart(3, '0')}`, key: trace.key, route: trace.route, resolved},
                  ])
                }>
                {resolved ? 'Yes' : 'No'}
              </button>
            ))}
            {latest && (
              <button type="button" onClick={() => setMemory([])}>
                Forget {memory.length}
              </button>
            )}
          </div>
          <p className={styles.aside} role="status">
            {latest ? `Recorded ${latest.id}: ${latest.route}, ${latest.resolved ? 'resolved' : 'not resolved'}.` : ''}
          </p>
        </div>
        <ol className={styles.trace}>
          <li>
            <strong>Hyperplane scores every route</strong>
            {trace.shortlist.map((item) => (
              <Bar key={item.route} label={item.route} value={item.probability} text={percent(item.probability)} tone="hyperplane" />
            ))}
            <Bar label="none" value={trace.none} text={percent(trace.none)} tone="muted" />
          </li>
          <li className={trace.source === 'cider' ? styles.escalated : undefined}>
            <strong>
              {
                {
                  vector: 'Cider is not asked',
                  cider: 'Cider chooses from the shortlist',
                  memory: 'A recorded outcome settles it',
                }[trace.source]
              }
            </strong>
            <p>
              {trace.source === 'vector' && `${percent(trace.confidence)} clears the threshold.`}
              {trace.source === 'cider' &&
                `The vector answer abstained at ${percent(trace.confidence)}. Scripted model confidence: ${percent(trace.fallback ?? 0)}.`}
              {trace.source === 'memory' && `${trace.evidence} went well for ${trace.route}, so no model is asked.`}
            </p>
          </li>
          <li>
            <strong aria-live="polite">Route: {trace.route}</strong>
            <p>Your application decides whether to act on it.</p>
          </li>
        </ol>
      </div>
    </Widget>
  );
}
