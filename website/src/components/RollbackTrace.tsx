import {useState, type ReactNode} from 'react';
import {Widget} from './Widget';
import styles from './widgets.module.css';

type Step = {tokens: string[]; rejected?: string; mark?: boolean; allowed: string; said: string};

// Tokens recorded from README.md's controlled-generation sample in the Cider repository.
const STEPS: Step[] = [
  {tokens: [], allowed: 'let', said: 'The grammar permits one shape: let v, a digit, then = 42.'},
  {tokens: ['let'], allowed: 'v', said: 'The model picks its first token. Only a legal one can win.'},
  {tokens: ['let', ' v'], mark: true, allowed: '0 to 9', said: 'The callback sees "let v" and takes a checkpoint.'},
  {
    tokens: ['let', ' v'],
    rejected: '1',
    mark: true,
    allowed: '= 42',
    said: 'The model picks 1. That is legal grammar, but the program knows v1 is taken.',
  },
  {
    tokens: ['let', ' v'],
    mark: true,
    allowed: '0 to 9, except 1',
    said: 'The callback masks token 1 and rolls back. Sequence, grammar and text all rewind.',
  },
  {tokens: ['let', ' v', '2'], mark: true, allowed: '= 42', said: 'The model picks again and gets 2.'},
  {
    tokens: ['let', ' v', '2', ' =', ' ', '4', '2'],
    mark: true,
    allowed: 'end of text',
    said: 'The mask is cleared and the rest follows. One rollback, no restart.',
  },
];

export default function RollbackTrace(): ReactNode {
  const [at, setAt] = useState(3);
  const step = STEPS[at];
  return (
    <Widget
      product="cider"
      title="Step through a rejected token"
      note="Tokens recorded from one greedy run of the sample with qwen3:0.6b. This page replays them; no model runs in your browser.">
      <div className={styles.tape} aria-live="polite">
        {step.tokens.map((token, i) => (
          <span key={i}>
            <code>{token.replaceAll(' ', '\u00b7')}</code>
            {step.mark && i === 1 && <em>checkpoint</em>}
          </span>
        ))}
        {step.rejected && (
          <span className={styles.rejected}>
            <code>{step.rejected}</code>
            <em>rejected</em>
          </span>
        )}
        <span className={styles.caret} aria-hidden="true" />
      </div>
      <p className={styles.said}>{step.said}</p>
      <p className={styles.aside}>
        Grammar and mask allow next: <strong>{step.allowed}</strong>
      </p>
      <div className={styles.buttons}>
        <button type="button" disabled={at === 0} onClick={() => setAt(at - 1)}>
          Back
        </button>
        <button type="button" className={styles.primary} onClick={() => setAt((at + 1) % STEPS.length)}>
          {at === STEPS.length - 1 ? 'Start over' : 'Next step'}
        </button>
        <span>
          {at + 1} of {STEPS.length}
        </span>
      </div>
    </Widget>
  );
}
