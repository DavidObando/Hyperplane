import {useEffect, useRef, useState, type ReactNode} from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {useLocation} from '@docusaurus/router';
import styles from './styles.module.css';

type Section = {title: string; url: string; excerpt: string};
type Page = {url: string; excerpt: string; meta: {title: string}; sub_results: Section[]};
type Pagefind = {
  options(options: {baseUrl: string}): Promise<void>;
  debouncedSearch(term: string): Promise<{results: {data(): Promise<Page>}[]} | null>;
};

let engine: Promise<Pagefind> | undefined;

function load(bundle: string, baseUrl: string): Promise<Pagefind> {
  // Built by `pagefind` after Docusaurus, so the bundler must not resolve it.
  engine ??= import(/* webpackIgnore: true */ `${bundle}pagefind.js`)
    .then(async (module: Pagefind) => {
      await module.options({baseUrl});
      return module;
    })
    .catch((error: unknown) => {
      engine = undefined;
      throw error;
    });
  return engine;
}

export default function SearchBar(): ReactNode {
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const [term, setTerm] = useState('');
  const [pages, setPages] = useState<Page[]>([]);
  const [status, setStatus] = useState('');
  const bundle = useBaseUrl('/pagefind/');
  const baseUrl = useBaseUrl('/');
  const {pathname} = useLocation();

  function open() {
    dialog.current?.showModal();
    input.current?.select();
  }

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        open();
      }
    }
    window.addEventListener('keydown', shortcut);
    return () => window.removeEventListener('keydown', shortcut);
  }, []);

  useEffect(() => dialog.current?.close(), [pathname]);

  useEffect(() => {
    let stale = false;
    if (!term.trim()) {
      setPages([]);
      setStatus('');
      return;
    }
    load(bundle, baseUrl)
      .then((pagefind) => pagefind.debouncedSearch(term))
      .then(async (found) => {
        if (!found || stale) return;
        const data = await Promise.all(found.results.slice(0, 8).map((result) => result.data()));
        if (stale) return;
        setPages(data);
        setStatus(data.length ? `${found.results.length} pages match` : `Nothing matches "${term}"`);
      })
      .catch(() => {
        if (!stale) setStatus('Search needs a production build: run npm run build, then npm run serve.');
      });
    return () => {
      stale = true;
    };
  }, [term, bundle, baseUrl]);

  return (
    <>
      <button type="button" className={styles.trigger} onClick={open} aria-keyshortcuts="Meta+K Control+K">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <circle cx="10" cy="10" r="6.5" />
          <path d="m15 15 6 6" />
        </svg>
        Search
      </button>
      <dialog
        ref={dialog}
        className={styles.dialog}
        aria-label="Search the documentation"
        onClick={(event) => event.target === dialog.current && dialog.current.close()}>
        <div className={styles.head}>
          <input
            ref={input}
            type="search"
            aria-label="Search terms"
            placeholder="Search the docs"
            value={term}
            onChange={(event) => setTerm(event.target.value)}
          />
          <button type="button" onClick={() => dialog.current?.close()}>
            Close
          </button>
        </div>
        <p role="status" className={styles.status}>
          {status}
        </p>
        <ul className={styles.results}>
          {pages.map((page) => (
            <li key={page.url}>
              <Link to={page.url} onClick={() => dialog.current?.close()}>
                {page.meta.title}
              </Link>
              {/* Pagefind escapes page text and adds only <mark>. */}
              <p dangerouslySetInnerHTML={{__html: page.excerpt}} />
              {page.sub_results
                .filter((section) => section.url !== page.url)
                .slice(0, 3)
                .map((section) => (
                  <Link key={section.url} className={styles.section} to={section.url} onClick={() => dialog.current?.close()}>
                    {section.title}
                  </Link>
                ))}
            </li>
          ))}
        </ul>
      </dialog>
    </>
  );
}
