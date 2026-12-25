import type {ReactNode} from 'react';
import Content from '@theme-original/DocItem/Content';
import type {Props} from '@theme/DocItem/Content';

export default function DocContent(props: Props): ReactNode {
  return (
    <div data-pagefind-body>
      <Content {...props} />
    </div>
  );
}
