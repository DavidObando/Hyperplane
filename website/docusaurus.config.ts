import type {PrismTheme} from 'prism-react-renderer';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';

const codeTheme: PrismTheme = {
  plain: {color: 'var(--hp-code-text)', backgroundColor: 'var(--hp-code-background)'},
  styles: [
    {types: ['comment', 'prolog', 'doctype'], style: {color: 'var(--hp-code-comment)'}},
    {types: ['keyword', 'boolean', 'atrule'], style: {color: 'var(--hp-code-keyword)'}},
    {types: ['string', 'char', 'attr-value', 'raw-string'], style: {color: 'var(--hp-code-string)'}},
    {types: ['number', 'constant', 'symbol'], style: {color: 'var(--hp-code-number)'}},
    {
      types: ['class-name', 'attr-name', 'annotation', 'builtin', 'builtin-type', 'tag', 'property'],
      style: {color: 'var(--hp-code-type)'},
    },
  ],
};

const hyperplane = 'https://github.com/DavidObando/Hyperplane';
const cider = 'https://github.com/DavidObando/Cider';

const config: Config = {
  title: 'Hyperplane + Cider',
  tagline: 'Vector decisions and local model inference for .NET',
  favicon: 'img/logo.svg',
  future: {v4: true},
  url: 'https://davidobando.github.io',
  baseUrl: '/Hyperplane/',
  organizationName: 'DavidObando',
  projectName: 'Hyperplane',
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  markdown: {hooks: {onBrokenMarkdownLinks: 'throw'}},
  i18n: {defaultLocale: 'en', locales: ['en']},
  presets: [
    [
      'classic',
      {
        docs: {sidebarPath: './sidebars.ts', editUrl: `${hyperplane}/tree/main/website/`},
        blog: false,
        theme: {customCss: './src/css/custom.css'},
      } satisfies Preset.Options,
    ],
  ],
  themeConfig: {
    image: 'img/social-preview.png',
    colorMode: {respectPrefersColorScheme: true},
    navbar: {
      title: 'Hyperplane + Cider',
      logo: {alt: '', src: 'img/logo.svg', srcDark: 'img/logo-dark.svg'},
      items: [
        {to: '/docs/intro', label: 'Docs', position: 'left', activeBaseRegex: '/docs/(intro|start|reference)'},
        {to: '/docs/hyperplane/concepts', label: 'Hyperplane', position: 'left', activeBaseRegex: '/docs/hyperplane/'},
        {to: '/docs/cider/concepts', label: 'Cider', position: 'left', activeBaseRegex: '/docs/cider/'},
        {
          to: '/docs/together/hybrid-routing',
          label: 'Together',
          position: 'left',
          activeBaseRegex: '/docs/together/',
        },
        {
          type: 'dropdown',
          label: 'GitHub',
          position: 'right',
          items: [
            {label: 'Hyperplane', href: hyperplane},
            {label: 'Cider', href: cider},
          ],
        },
      ],
    },
    footer: {
      links: [
        {
          title: 'Start',
          items: [
            {label: 'Your first decision', to: '/docs/start/first-decision'},
            {label: 'Your first model', to: '/docs/start/first-model'},
            {label: 'Install', to: '/docs/start/install'},
          ],
        },
        {
          title: 'Reference',
          items: [
            {label: 'Packages', to: '/docs/reference/packages'},
            {label: 'Limits', to: '/docs/reference/limits'},
            {label: 'Evidence', to: '/docs/reference/evidence'},
            {label: 'Glossary', to: '/docs/reference/glossary'},
          ],
        },
        {
          title: 'Projects',
          items: [
            {label: 'Hyperplane', href: hyperplane},
            {label: 'Cider', href: cider},
            {label: 'G#', href: 'https://davidobando.github.io/gsharp/'},
            {label: 'Venn', href: 'https://markrussinovich.github.io/venn-vdm/'},
          ],
        },
      ],
      copyright: 'MIT licensed. Hyperplane is an independent port of Venn by Mark Russinovich.',
    },
    prism: {theme: codeTheme, darkTheme: codeTheme, additionalLanguages: ['csharp', 'bash', 'json']},
  } satisfies Preset.ThemeConfig,
};

export default config;
