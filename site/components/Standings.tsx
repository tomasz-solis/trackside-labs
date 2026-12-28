import type { Standing } from "../lib/schema.ts";
import { total } from "../lib/season.ts";
import styles from "./Season.module.css";

/** Everyone in the championship, by points. The bar compares with the first one. */
export function Standings({ who, rows, called = (name) => name }: { who: string; rows: readonly Standing[]; called?: (name: string) => string }) {
  const most = Math.max(1, ...rows.map(total));
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">{who}</th>
          <th scope="col" className={styles.number}>
            Wins
          </th>
          <th scope="col" colSpan={2} className={styles.number}>
            Points
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((one) => (
          <tr key={one.name}>
            <th scope="row">{called(one.name)}</th>
            <td className={styles.number}>{one.wins}</td>
            <td className={styles.bar} aria-hidden="true">
              <i style={{ width: `${((100 * total(one)) / most).toFixed(1)}%` }} />
            </td>
            <td className={styles.number}>{total(one)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
