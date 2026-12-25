import {useId, type ReactNode} from 'react';
import styles from './widgets.module.css';

type Product = 'hyperplane' | 'cider';

export function Widget({
  title,
  note,
  product,
  children,
}: {
  title: string;
  note: ReactNode;
  product: Product;
  children: ReactNode;
}): ReactNode {
  const id = useId();
  return (
    <section className={`${styles.widget} ${styles[product]}`} aria-labelledby={id} data-pagefind-ignore>
      <p className={styles.title} id={id}>
        {title}
      </p>
      {children}
      <p className={styles.note}>{note}</p>
    </section>
  );
}

export function Bar({
  label,
  value,
  text,
  tone = 'accent',
  picked = false,
}: {
  label: string;
  value: number;
  text: string;
  tone?: 'accent' | 'hyperplane' | 'cider' | 'muted';
  picked?: boolean;
}): ReactNode {
  return (
    <div className={`${styles.bar} ${picked ? styles.picked : ''}`}>
      <span>{label}</span>
      <span className={styles.track} aria-hidden="true">
        <i className={styles[`tone_${tone}`]} style={{width: `${100 * value}%`}} />
      </span>
      <output>{text}</output>
    </div>
  );
}

export function Slider({
  label,
  value,
  text,
  onChange,
  min = 0,
  max = 1,
  step = 0.01,
}: {
  label: string;
  value: number;
  text: string;
  onChange(value: number): void;
  min?: number;
  max?: number;
  step?: number;
}): ReactNode {
  const id = useId();
  return (
    <div className={styles.slider}>
      <label htmlFor={id}>{label}</label>
      <output htmlFor={id}>{text}</output>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={text}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}
