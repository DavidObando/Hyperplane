import type {ReactNode} from 'react';
import Link from '@docusaurus/Link';
import CodeBlock from '@theme/CodeBlock';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';
import MDXContent from '@theme/MDXContent';
import DecisionField from '@site/src/components/DecisionField';
import RollbackTrace from '@site/src/components/RollbackTrace';
import RoutingLab from '@site/src/components/RoutingLab';
import Decision from '@site/docs/_home/decision.mdx';
import styles from './index.module.css';

type Verb = {name: string; to: string; text: string};

const hyperplane: Verb[] = [
  {name: 'Decide', to: '/docs/hyperplane/decide', text: 'Pick one of your options, or abstain when it is too close.'},
  {name: 'Remember', to: '/docs/hyperplane/remember', text: 'Find what worked in similar cases, with the case IDs.'},
  {name: 'Learn', to: '/docs/hyperplane/learn', text: 'Fit a small model from labels, in a batch or as they arrive.'},
  {name: 'Compare', to: '/docs/hyperplane/compare', text: 'Detect drifting inputs and evaluate a policy from its logs.'},
];

const cider: Verb[] = [
  {name: 'Decide', to: '/docs/cider/decide', text: 'Read the probability of each permitted answer. Nothing is generated.'},
  {name: 'Generate', to: '/docs/cider/generate', text: 'Write under a grammar, veto a token, and rewind.'},
  {name: 'Embed', to: '/docs/cider/embed', text: 'Turn text into vectors that record which model made them.'},
];

function Product({name, className, summary, verbs}: {
  name: string;
  className: string;
  summary: string;
  verbs: Verb[];
}): ReactNode {
  return (
    <div className={`${styles.product} ${className}`}>
      <Heading as="h2">{name}</Heading>
      <p>{summary}</p>
      <dl>
        {verbs.map((verb) => (
          <div key={verb.name}>
            <dt>
              <Link to={verb.to}>{verb.name}</Link>
            </dt>
            <dd>{verb.text}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export default function Home(): ReactNode {
  return (
    <Layout
      title="Vector decisions and local models for .NET"
      description="Hyperplane routes, recalls and learns over embeddings in managed .NET code. Cider reads decisions, constrained text and embeddings from local GGUF models.">
      <main className={styles.home} data-pagefind-body>
        <header className={styles.hero}>
          <div>
            <Heading as="h1">Let your .NET app decide, locally.</Heading>
            <p className={styles.lede}>
              Hyperplane routes, recalls and learns over embeddings in managed code. Cider reads decisions, constrained
              text and embeddings from local models. Use either one, or let Hyperplane call Cider only when the vectors
              can&rsquo;t settle it.
            </p>
            <div className={styles.actions}>
              <Link className={`${styles.button} ${styles.blue}`} to="/docs/start/first-decision">
                Make a first decision
              </Link>
              <Link className={`${styles.button} ${styles.orange}`} to="/docs/start/first-model">
                Run a first model
              </Link>
            </div>
          </div>
          <DecisionField />
        </header>

        <section className={styles.products} aria-label="The two libraries">
          <Product
            name="Hyperplane"
            className={styles.blue}
            summary="Bring vectors. Pure managed .NET, with no native dependencies and no model."
            verbs={hyperplane}
          />
          <Product
            name="Cider"
            className={styles.orange}
            summary="Bring a GGUF model. It runs in your process through llama.cpp, with no server to operate."
            verbs={cider}
          />
        </section>

        <section className={styles.pair}>
          <div>
            <Heading as="h2">Ask once, answer many times</Heading>
            <p>
              Register a question as a set of option vectors. Every later decision is arithmetic on the vector you
              already have, with no prompt to build or parse.
            </p>
            <p>
              The second ticket sits near the boundary, so Hyperplane returns <code>none</code> instead of guessing.
              These coordinates are hand-written and the probabilities uncalibrated. <Link to="/docs/hyperplane/calibrate">Calibrate</Link> on
              your own data before a threshold means anything.
            </p>
          </div>
          <div>
            <MDXContent>
              <Decision />
            </MDXContent>
          </div>
        </section>

        <section className={styles.pair}>
          <div>
            <Heading as="h2">Reject one token, keep the rest</Heading>
            <p>
              A grammar knows which names are legal. Only your program knows which are taken. Cider hands you each token
              as it is chosen, so you can refuse it, rewind to a checkpoint and continue from there.
            </p>
            <p>
              <Link to="/docs/cider/generate">See the code behind this trace</Link>
            </p>
          </div>
          <RollbackTrace />
        </section>

        <section>
          <div className={styles.intro}>
            <Heading as="h2">Ask the model only when the vectors can&rsquo;t tell</Heading>
            <p>
              <code>HybridRouter</code> scores your whole catalog in Hyperplane. If that answer abstains, Cider chooses
              from the shortlist. Record what happened and the next similar ticket can skip the model.
            </p>
          </div>
          <RoutingLab />
          <p>
            <Link to="/docs/together/hybrid-routing">Build a hybrid router</Link> or{' '}
            <Link to="/docs/together/dispatch">run the full sample app</Link>.
          </p>
        </section>

        <section className={styles.products} aria-label="Install">
          <div>
            <Heading as="h2">Install Hyperplane</Heading>
            <CodeBlock language="bash">dotnet add package Hyperplane.NET</CodeBlock>
            <p>.NET 10. No weights and no native library.</p>
          </div>
          <div>
            <Heading as="h2">Install Cider</Heading>
            <CodeBlock language="bash">
              {'dotnet add package Cider.Native\ndotnet add package Cider.Native.Runtime.osx-arm64\nollama pull qwen3:0.6b'}
            </CodeBlock>
            <p>
              .NET 10, a <Link to="/docs/cider/models-and-devices">runtime package for your platform</Link> and a model.
              Ollama only downloads the weights.
            </p>
          </div>
        </section>

        <section>
          <div className={styles.intro}>
            <Heading as="h2">Check it before you rely on it</Heading>
            <ul>
              <li>
                <Link to="/docs/reference/evidence">What has been measured</Link>, on which hardware, and what the
                numbers don&rsquo;t show.
              </li>
              <li>
                <Link to="/docs/reference/limits">Every operational limit</Link> in one table.
              </li>
              <li>
                <Link to="/docs/reference/design-decisions">Why it works this way</Link>: the design records of both
                projects, by question.
              </li>
            </ul>
          </div>
        </section>
      </main>
    </Layout>
  );
}
