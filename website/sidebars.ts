import type {SidebarsConfig} from '@docusaurus/plugin-content-docs';

const sidebars: SidebarsConfig = {
  docs: [
    'intro',
    {
      type: 'category',
      label: 'Start here',
      collapsed: false,
      items: ['start/first-decision', 'start/first-model', 'start/install'],
    },
    {
      type: 'category',
      label: 'Hyperplane',
      collapsed: false,
      className: 'hp-sidebar-hyperplane',
      items: [
        'hyperplane/concepts',
        'hyperplane/decide',
        'hyperplane/remember',
        'hyperplane/learn',
        'hyperplane/compare',
        'hyperplane/calibrate',
        'hyperplane/server',
      ],
    },
    {
      type: 'category',
      label: 'Cider',
      collapsed: false,
      className: 'hp-sidebar-cider',
      items: [
        'cider/concepts',
        'cider/decide',
        'cider/generate',
        'cider/embed',
        'cider/models-and-devices',
        'cider/server',
      ],
    },
    {
      type: 'category',
      label: 'Use them together',
      collapsed: false,
      items: ['together/text-to-decisions', 'together/hybrid-routing', 'together/dispatch'],
    },
    {
      type: 'category',
      label: 'Reference',
      items: [
        'reference/packages',
        'reference/limits',
        'reference/evidence',
        'reference/design-decisions',
        'reference/glossary',
      ],
    },
  ],
};

export default sidebars;
