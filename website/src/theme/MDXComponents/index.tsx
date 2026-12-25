import {useEffect, useRef, useState, type ComponentProps, type ReactNode} from 'react';
import Components from '@theme-original/MDXComponents';
import type {MDXComponentsObject} from '@theme/MDXComponents';
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import DecisionField from '@site/src/components/DecisionField';
import LogitReadout from '@site/src/components/LogitReadout';
import OutcomeMemory from '@site/src/components/OutcomeMemory';
import RollbackTrace from '@site/src/components/RollbackTrace';
import RoutingLab from '@site/src/components/RoutingLab';

/** Keyboard users can scroll a wide table only if it takes focus. */
function Table(props: ComponentProps<'table'>): ReactNode {
  const ref = useRef<HTMLTableElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const table = ref.current;
    if (!table) return;
    const observer = new ResizeObserver(() => setScrolls(table.scrollWidth > table.clientWidth));
    // A late font widens the rows without resizing the table's own box.
    for (const element of [table, ...table.children]) observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return <table {...props} ref={ref} tabIndex={scrolls ? 0 : undefined} />;
}

const components: MDXComponentsObject = {
  ...Components,
  Tabs,
  TabItem,
  DecisionField,
  LogitReadout,
  OutcomeMemory,
  RollbackTrace,
  RoutingLab,
  table: Table,
};

export default components;
