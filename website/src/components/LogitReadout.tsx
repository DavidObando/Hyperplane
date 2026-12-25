import {useState, type ReactNode} from 'react';
import {choiceConfidence, percent, softmax} from './scoring';
import {Bar, Slider, Widget} from './Widget';
import styles from './widgets.module.css';

const LABELS = ['billing', 'technical', 'account'];

export default function LogitReadout(): ReactNode {
  const [logits, setLogits] = useState([14.2, 17.1, 11.8]);
  const [other, setOther] = useState(19);
  const probabilities = softmax(logits);
  const best = probabilities.indexOf(Math.max(...probabilities));
  return (
    <Widget
      product="cider"
      title="Move a score and read the answer"
      note="Illustrative: hand-written scores, using Cider's formula for Choice confidence. Real prompts label the options with single tokens and read those scores.">
      <div className={styles.split}>
        <div className={styles.controls}>
          {LABELS.map((label, i) => (
            <Slider
              key={label}
              label={`Score for ${label}`}
              min={0}
              max={24}
              step={0.1}
              value={logits[i]}
              text={logits[i].toFixed(1)}
              onChange={(x) => setLogits(logits.map((old, j) => (i === j ? x : old)))}
            />
          ))}
          <Slider
            label={'Score for "The" (not a permitted answer)'}
            min={0}
            max={24}
            step={0.1}
            value={other}
            text={other.toFixed(1)}
            onChange={setOther}
          />
        </div>
        <div>
          <p className={styles.verdict} aria-live="polite">
            {LABELS[best]}
            <span>confidence {choiceConfidence(probabilities).toFixed(2)}</span>
          </p>
          {LABELS.map((label, i) => (
            <Bar key={label} label={label} value={probabilities[i]} text={percent(probabilities[i])} picked={i === best} />
          ))}
          <Bar label={'"The"'} value={0} text="ignored" tone="muted" />
          <p className={styles.aside}>
            {other > Math.max(...logits)
              ? 'Left to write freely, the model would start with "The". The readout never considers it.'
              : 'Only the permitted answers share the probability.'}
          </p>
        </div>
      </div>
    </Widget>
  );
}
